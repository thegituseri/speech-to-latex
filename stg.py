import os
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"

import faster_whisper
import torch
import sounddevice as sd
import numpy as np
import queue
import threading
import time
import sys
from pynput import keyboard
import matplotlib.pyplot as plt


from getlatex import text_to_math_expr, show_equation


class EquationViewer:
    def __init__(self, fontsize=24, fig_width=7, fig_height=2.2):
        self.fontsize = fontsize
        self.base_fig_width = fig_width
        self.base_fig_height = fig_height
        
        self.fig = plt.figure(figsize=(fig_width, fig_height))
        self.ax = self.fig.add_axes([0.04, 0.08, 0.92, 0.84])
        self.ax.axis('off')

        self.text_obj = self.ax.text(
            0.5, 0.5,
            "",
            fontsize=fontsize,
            ha='center',
            va='center',
            transform=self.ax.transAxes
        )

        plt.title("Equation", fontsize=fontsize-6, pad=8, alpha=0.75)

        plt.ion()
        plt.show()
        
        try:
            mng = plt.get_current_fig_manager()
            mng.window.showMaximized()
        except:
            try:
                mng.frame.Maximize(True)
            except:
                pass

    def _calculate_figure_size(self, text: str) -> tuple:
        text_len = len(text)
        
        width = self.base_fig_width
        height = self.base_fig_height
        
        if text_len > 10:
            width = max(10, min(20, self.base_fig_width + (text_len - 10) * 0.15))
        
        if text_len > 40:
            height = max(3, self.base_fig_height + (text_len - 40) * 0.02)
        
        return width, height

    def _calculate_fontsize(self, text: str, fig_width: float) -> int:
        text_len = len(text)
        base_fs = self.fontsize
        
        if text_len > 15:
            scale = max(0.5, 1 - (text_len - 15) * 0.015)
            base_fs = int(self.fontsize * scale)
        
        return max(10, base_fs)

    def update(self, text: str):
        math_str = text_to_math_expr(text)
        display_latex = f"${math_str}$"

        new_width, new_height = self._calculate_figure_size(math_str)
        
        new_fontsize = self._calculate_fontsize(math_str, new_width)
        
        current_size = self.fig.get_size_inches()
        resize_needed = current_size[0] != new_width or current_size[1] != new_height
        
        if resize_needed:
            self.fig.set_size_inches(new_width, new_height)
        
        self.text_obj.set_fontsize(new_fontsize)
        self.text_obj.set_text(display_latex)

        self.fig.canvas._dpi = self.fig.dpi
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

MODEL_SIZE = "distil-large-v3"   
LANGUAGE = "en"
SAMPLE_RATE = 16000
BLOCK_SIZE = 4000                       
CONTEXT_SECONDS = 30

print("Loading model (GPU if available)")
model = faster_whisper.WhisperModel(
    MODEL_SIZE,
    device="cuda" if torch.cuda.is_available() else "cpu",
    compute_type="float16" if torch.cuda.is_available() else "int8",
)
print("Model loaded")


audio_queue = queue.Queue()
full_audio = np.array([], dtype=np.float32)
current_text = "5x"
is_recording = False
changed = False
stream: sd.InputStream = None
lock = threading.Lock()



def audio_callback(indata, frames, time_info, status):
    if status:
        print(status, file=sys.stderr)
    if is_recording:
        audio_queue.put(indata.copy()[:, 0])


def graph_loop():
    global changed, current_text
    viewer = EquationViewer()
    viewer.update(current_text)
    while True:
        if changed:
            with lock:
                viewer.update(current_text)
                changed = False
        time.sleep(0.1)


def process_loop():
    global full_audio, current_text, changed

    
    while True:
        if not is_recording:
            time.sleep(0.08)
            with lock:
                changed = False
            continue

        try:
            chunk = []
            start = time.time()
            while is_recording:
                try:
                    data = audio_queue.get(timeout=0.12)
                    chunk.append(data)
                except queue.Empty:
                    continue
            

            if not chunk:
                continue
            
            print("translating", flush=True)

            chunk_np = np.concatenate(chunk)

            segments, info = model.transcribe(
                chunk_np,
                language=LANGUAGE,
                beam_size=5,
                vad_filter=False,
                without_timestamps=True
            )

            new_text = " ".join(s.text.strip() for s in segments if s.text.strip()).strip()
            if new_text:
                with lock:
                    print(new_text)
                    print(text_to_math_expr(new_text))
                    current_text = new_text
                    changed = True

        except Exception as e:
            print(f"Processing error: {e}", file=sys.stderr)
            time.sleep(0.5)

def on_press(key):
    global is_recording, stream

    try:
        if key.char == 'r' and not is_recording:
            print("\nRecording… (hold 'r')", flush=True)
            with lock:
                is_recording = True
                current_text = ""

            if stream is None or stream.closed:
                stream = sd.InputStream(
                    samplerate=SAMPLE_RATE,
                    blocksize=BLOCK_SIZE,
                    device=None,
                    channels=1,
                    dtype="float32",
                    callback=audio_callback
                )
                stream.start()
    except AttributeError:
        pass


def on_release(key):
    global is_recording

    try:
        if key.char == 'r':
            print("\nStopped.", flush=True)
            with lock:
                is_recording = False

    except AttributeError:
        pass

    if key == keyboard.Key.esc:
        print("\nExiting...")
        return False



def key_listen():

    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()

    try:
        listener.join()
    except KeyboardInterrupt:
        pass

    if stream is not None:
        try:
            stream.stop()
            stream.close()
        except:
            pass

    listener.stop()
    print("Done.")

if __name__ == "__main__":
    print(f"Push-to-talk mode — hold 'r' to speak → transcribe")
    print("Press ESC to quit\n")

    processor = threading.Thread(target=process_loop, daemon=True)
    processor.start()

    processor_2 = threading.Thread(target=key_listen, daemon=True)
    processor_2.start()

    graph_loop()


