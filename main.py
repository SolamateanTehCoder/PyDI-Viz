import mido
import cupy as cp
import subprocess
import os
import threading
import customtkinter as ctk
from tkinter import filedialog

def parse_midi(file_path):
    mid = mido.MidiFile(file_path)
    notes = []
    active_notes = {}
    current_time = 0.0
    for msg in mid:
        current_time += msg.time
        if msg.type == 'note_on' and msg.velocity > 0:
            active_notes[(msg.note, msg.channel)] = current_time
        elif msg.type == 'note_off' or (msg.type == 'note_on' and msg.velocity == 0):
            if (msg.note, msg.channel) in active_notes:
                start_time = active_notes.pop((msg.note, msg.channel))
                notes.append({'note': msg.note, 'start': start_time, 'end': current_time})
    return notes

def synthesize_audio(midi_path, sf2_path, temp_wav_path):
    print(f"--- Step 1: Synthesizing Audio with FluidSynth ---")
    # -ni: no interface, -F: render to file, -r: sample rate
    cmd = ['fluidsynth', '-ni', '-F', temp_wav_path, '-r', '44100', sf2_path, midi_path]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        if os.path.exists(temp_wav_path) and os.path.getsize(temp_wav_path) > 1000:
            return True
    except Exception as e:
        print(f"Audio synthesis failed: {e}")
    return False

def create_visualizer(midi_path, sf2_path, output_path, width=854, height=480, fps=24, codec='hevc_nvenc', progress_callback=None, status_callback=None):
    # Dynamic Scaling
    if height >= 2160: # 4K
        fall_speed, piano_height = 950, 260
    elif height >= 1440:
        fall_speed, piano_height = 650, 180
    elif height >= 1080:
        fall_speed, piano_height = 500, 140
    elif height >= 720:
        fall_speed, piano_height = 350, 100
    else: # 480p
        fall_speed, piano_height = 250, 60
        
    temp_audio = "temp_render.wav"
    
    if not synthesize_audio(midi_path, sf2_path, temp_audio):
        if status_callback: status_callback("Error: Audio failed. Verify FluidSynth/SoundFont.")
        print("Audio failed. Verify your SoundFont path and FluidSynth installation.")
        return
    
    notes = parse_midi(midi_path)
    if not notes: return
    total_duration = max(note['end'] for note in notes) + 2.0
    total_frames = int(total_duration * fps)

    # --- GPU Memory Management & Colors ---
    # Every color is a CuPy array to prevent 'AttributeError'
    white_key_clr = cp.array([245, 245, 250], dtype=cp.uint8)
    black_key_clr = cp.array([15, 15, 20], dtype=cp.uint8)
    piano_base_clr = cp.array([10, 10, 15], dtype=cp.uint8)
    active_glow_clr = cp.array([255, 255, 255], dtype=cp.uint8)
    
    # Trails: 0.92 = long burning trails, 0.80 = short trails
    bg_fade_factor = 0.90 

    # Keyboard Math (standard 88 keys)
    white_keys, white_width = 52, width // 52
    black_width, black_height = int(white_width * 0.68), int(piano_height * 0.65)
    keys = {}
    w_idx = 0
    for n in range(21, 109):
        is_b = (n % 12) in [1, 3, 6, 8, 10]
        if not is_b:
            x1 = w_idx * white_width
            keys[n] = {'x1': x1, 'x2': x1 + white_width - 2, 'is_black': False}
            w_idx += 1
        else:
            center = w_idx * white_width
            keys[n] = {'x1': center - (black_width // 2), 'x2': center + (black_width // 2), 'is_black': True}

    # Pre-render the piano layout directly in VRAM
    piano_static = cp.full((piano_height, width, 3), piano_base_clr, dtype=cp.uint8)
    for n, k in keys.items():
        if not k['is_black']: piano_static[:, k['x1']:k['x2']] = white_key_clr
    for n, k in keys.items():
        if k['is_black']: piano_static[:black_height, k['x1']:k['x2']] = black_key_clr

    # Precompile Note Colors and Glows to GPU (VRAM)
    key_colors = {}
    key_glows = {}
    for sn in range(21, 109):
        hue = (sn - 21) / 88
        c = cp.array([int(255 * (1-hue)), int(100 + 155 * hue), int(255 * hue)], dtype=cp.uint8)
        key_colors[sn] = c
        key_glows[sn] = c // 4

    # --- GPU Encoding Engine (NVENC + Crash Proofing) ---
    ffmpeg_cmd = [
        'ffmpeg', '-y',
        '-f', 'rawvideo', '-vcodec', 'rawvideo', '-s', f'{width}x{height}',
        '-pix_fmt', 'rgb24', '-r', str(fps), '-i', '-', 
        '-i', temp_audio,
        '-c:v', codec,                 # Dynamic GPU Codec
        '-preset', 'p2' if 'nvenc' in codec else 'fast',
        '-tune', 'ull' if 'nvenc' in codec else 'zerolatency',
        '-movflags', '+frag_keyframe+empty_moov+default_base_moof', # Playable even if interrupted
        '-flush_packets', '1',          # Write to SSD instantly per frame
        '-rc', 'vbr', '-cq', '19',      # High quality variable bitrate
        '-c:a', 'aac', '-b:a', '320k',
        '-map', '0:v:0', '-map', '1:a:0', '-shortest',
        output_path
    ]

    process = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
    
    # Initialize the frame buffer in VRAM
    full_frame = cp.zeros((height, width, 3), dtype=cp.uint8)

    print(f"--- Step 2: GPU Rendering & Encoding ({total_frames} frames) ---")
    try:
        for f_idx in range(total_frames):
            t = f_idx / fps
            
            # A. GPU Particle Trail: Shift up and slight blur to create "flurry fires" effect
            trail = full_frame[:-piano_height, :]
            shifted = cp.zeros_like(trail)
            trail_u16 = trail[2:].astype(cp.uint16)
            shifted[:-2, 1:-1] = ((trail_u16[:, :-2] + trail_u16[:, 1:-1]*2 + trail_u16[:, 2:]) // 4).astype(cp.uint8)
            full_frame[:-piano_height, :] = (shifted * bg_fade_factor).astype(cp.uint8)
            
            # B. Draw Static Piano at Bottom
            full_frame[-piano_height:, :] = piano_static
            
            active_keys = set()
            for n in notes:
                sn = max(21, min(108, n['note']))
                if n['start'] <= t <= n['end']: active_keys.add(sn)
                
                # Vertical Position Math
                y_bot = (height - piano_height) - int((n['start'] - t) * fall_speed)
                y_top = (height - piano_height) - int((n['end'] - t) * fall_speed)
                
                if y_bot > 0 and y_top < (height - piano_height):
                    y1 = max(0, int(y_top))
                    y2 = min(height - piano_height, int(y_bot))
                    if y2 > y1:
                        k = keys[sn]
                        c_note = key_colors[sn]
                        
                        # Draw the crisp falling note (removed the thick chunky side-glow that looked like a ghost note)
                        full_frame[y1:y2, k['x1']:k['x2']] = c_note

            # C. Draw Key Press Visual Feedback & Fire Sparks
            if active_keys:
                emitter_h = 4
                y1_e = height - piano_height - emitter_h
                y2_e = height - piano_height
                spark_mask = cp.random.rand(emitter_h, width) > 0.75

            # 1. Draw Active White Keys and Sparks
            for sn in active_keys:
                k = keys[sn]
                c = key_colors[sn]
                if not k['is_black']:
                    # Rich note color instead of dull white
                    full_frame[-piano_height:, k['x1']:k['x2']] = c
                
                # Draw fiery spark particles shooting out of the hit point
                em_x1 = max(0, k['x1'] - 12)
                em_x2 = min(width, k['x2'] + 12)
                mask = spark_mask[:, em_x1:em_x2]
                region = full_frame[y1_e:y2_e, em_x1:em_x2].astype(cp.uint16)
                # Intense core heat (3x brightness) to make sparks "pop"
                hot_c = cp.clip(c.astype(cp.uint16) * 3, 0, 255) 
                spark_pixels = (mask[..., cp.newaxis] * hot_c).astype(cp.uint16)
                region += spark_pixels
                full_frame[y1_e:y2_e, em_x1:em_x2] = cp.clip(region, 0, 255).astype(cp.uint8)
            
            # 2. Redraw static black keys over the white key glow to preserve shapes
            for _, k in keys.items():
                if k['is_black']:
                    full_frame[-piano_height:-piano_height+black_height, k['x1']:k['x2']] = black_key_clr

            # 3. Draw Active Black Keys
            for sn in active_keys:
                k = keys[sn]
                c = key_colors[sn]
                if k['is_black']:
                    full_frame[-piano_height:-piano_height+black_height, k['x1']:k['x2']] = c

            # D. Push VRAM buffer to FFmpeg pipe (NVENC takes over here)
            process.stdin.write(full_frame.get().tobytes())
            
            if f_idx % max(1, fps // 4) == 0:
                if progress_callback:
                    progress_callback(f_idx, total_frames)
                else:
                    print(f"Progress: {f_idx}/{total_frames} frames rendered", end='\r')

    except Exception as e:
        if status_callback: status_callback(f"Render Interrupted: {str(e)}")
        print(f"\nStopping: {e}")
    except KeyboardInterrupt:
        print("\nStopping... Rendered file will be saved and playable.")
    finally:
        process.stdin.close()
        process.wait()
        if os.path.exists(temp_audio):
            os.remove(temp_audio)
        print(f"\nDone! Final video: {output_path}")

class MIDIVisualizerApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Antigravity MIDI Engine")
        self.geometry("650x650")
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        
        # Defaults
        self.midi_path = ctk.StringVar()
        self.sf2_path = ctk.StringVar(value=r"C:\VLC\soundfont.sf2")
        self.out_path = ctk.StringVar(value="output.mkv")
        
        self.res_var = ctk.StringVar(value="1920x1080")
        self.fps_var = ctk.StringVar(value="60")
        self.codec_var = ctk.StringVar(value="HEVC (H.265)")

        self.build_ui()

    def build_ui(self):
        # Header
        header = ctk.CTkLabel(self, text="Antigravity MIDI Engine", font=ctk.CTkFont(size=24, weight="bold"))
        header.pack(pady=(20, 10))

        # Files Frame
        f_frame = ctk.CTkFrame(self)
        f_frame.pack(padx=20, pady=10, fill="x")
        self.add_file_row(f_frame, "MIDI File", self.midi_path, self.browse_midi)
        self.add_file_row(f_frame, "SoundFont", self.sf2_path, self.browse_sf2)
        self.add_file_row(f_frame, "Output Video", self.out_path, self.browse_out)

        # Settings Frame
        s_frame = ctk.CTkFrame(self)
        s_frame.pack(padx=20, pady=10, fill="x")
        
        # Resolution
        r_row = ctk.CTkFrame(s_frame, fg_color="transparent")
        r_row.pack(fill="x", padx=10, pady=10)
        ctk.CTkLabel(r_row, text="Resolution (WxH):").pack(side="left")
        ctk.CTkEntry(r_row, textvariable=self.res_var, width=140).pack(side="right")

        # FPS
        f_row = ctk.CTkFrame(s_frame, fg_color="transparent")
        f_row.pack(fill="x", padx=10, pady=10)
        ctk.CTkLabel(f_row, text="Framerate (FPS):").pack(side="left")
        ctk.CTkEntry(f_row, textvariable=self.fps_var, width=140).pack(side="right")

        # Codec
        c_row = ctk.CTkFrame(s_frame, fg_color="transparent")
        c_row.pack(fill="x", padx=10, pady=10)
        ctk.CTkLabel(c_row, text="Video Compression:").pack(side="left")
        ctk.CTkOptionMenu(c_row, variable=self.codec_var, values=["HEVC (H.265)", "H.264", "H.264 (CPU - Slow)"]).pack(side="right")

        # Progress & Render
        self.status_lbl = ctk.CTkLabel(self, text="Ready", text_color="gray")
        self.status_lbl.pack(pady=(20, 5))
        
        self.progress_bar = ctk.CTkProgressBar(self)
        self.progress_bar.pack(padx=40, pady=10, fill="x")
        self.progress_bar.set(0)

        self.render_btn = ctk.CTkButton(self, text="Start Render", font=ctk.CTkFont(size=16, weight="bold"), height=40, command=self.start_render_thread)
        self.render_btn.pack(pady=20)

    def add_file_row(self, parent, label_text, str_var, cmd):
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=10, pady=10)
        ctk.CTkLabel(row, text=label_text, width=80, anchor="w").pack(side="left")
        ctk.CTkEntry(row, textvariable=str_var, width=330).pack(side="left", padx=10)
        ctk.CTkButton(row, text="Browse", width=60, command=cmd).pack(side="right")

    def browse_midi(self):
        path = filedialog.askopenfilename(filetypes=[("MIDI Files", "*.mid *.midi")])
        if path: self.midi_path.set(path)
        
    def browse_sf2(self):
        path = filedialog.askopenfilename(filetypes=[("SoundFont Files", "*.sf2")])
        if path: self.sf2_path.set(path)
        
    def browse_out(self):
        path = filedialog.asksaveasfilename(defaultextension=".mkv", filetypes=[("Matroska Video", "*.mkv"), ("MP4 Video", "*.mp4")])
        if path: self.out_path.set(path)

    def update_progress(self, current, total):
        pct = current / total
        self.after(0, self.progress_bar.set, pct)
        self.after(0, self.status_lbl.configure, {"text": f"Rendering: {current}/{total} frames ({int(pct*100)}%)", "text_color": "#00ff00"})

    def update_status(self, msg):
        self.after(0, self.status_lbl.configure, {"text": msg, "text_color": "white"})
        if "Done" in msg or "Error" in msg or "Interrupted" in msg:
            self.after(0, self.render_btn.configure, {"state": "normal"})

    def start_render_thread(self):
        if not self.midi_path.get() or not os.path.exists(self.midi_path.get()):
            self.status_lbl.configure(text="Error: Valid MIDI file required!", text_color="red")
            return
        if not self.sf2_path.get() or not os.path.exists(self.sf2_path.get()):
            self.status_lbl.configure(text="Error: Valid SoundFont (.sf2) required!", text_color="red")
            return

        self.render_btn.configure(state="disabled")
        self.progress_bar.set(0)
        self.status_lbl.configure(text="Preparing rendering engine...", text_color="white")

        # Parse settings
        try:
            w_str, h_str = self.res_var.get().lower().split('x')
            w, h = int(w_str.strip()), int(h_str.strip())
            fps = int(self.fps_var.get().strip())
        except Exception:
            self.status_lbl.configure(text="Error: Invalid Resolution/FPS format!", text_color="red")
            self.render_btn.configure(state="normal")
            return

        codec_map = {
            "HEVC (H.265)": "hevc_nvenc",
            "H.264": "h264_nvenc",
            "H.264 (CPU - Slow)": "libx264"
        }
        codec = codec_map.get(self.codec_var.get(), "hevc_nvenc")

        threading.Thread(target=self._render_worker, args=(w, h, fps, codec), daemon=True).start()

    def _render_worker(self, w, h, fps, codec):
        try:
            create_visualizer(
                self.midi_path.get(), 
                self.sf2_path.get(), 
                self.out_path.get(),
                width=w, height=h, fps=fps, codec=codec,
                progress_callback=self.update_progress,
                status_callback=self.update_status
            )
            self.update_status(f"Done! Saved to {self.out_path.get()}")
        except Exception as e:
            self.update_status(f"Fatal Error: {e}")

if __name__ == "__main__":
    try:
        app = MIDIVisualizerApp()
        app.mainloop()
    except Exception as e:
        print(f"Failed to start GUI. If you are missing dependencies, run: pip install customtkinter")
        print(f"Error: {e}")
