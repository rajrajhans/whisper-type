#!/usr/bin/env python3
"""
WhisperType — Press Ctrl+Shift+Space, speak, and text appears at your cursor.

Requirements:
    - macOS (uses pbcopy/pbpaste, osascript, afplay)
    - Accessibility permission for your terminal app
      (System Settings → Privacy & Security → Accessibility)
    - Microphone permission (prompted on first use)
"""

import os
import sys
import time
import tempfile
import subprocess
import threading
import atexit
import ctypes
import numpy as np
import sounddevice as sd
import wave
from openai import OpenAI
from pynput import keyboard
from pynput.keyboard import Key


# ── Load .env ────────────────────────────────────────────────────

def load_dotenv():
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if os.path.exists(env_path):
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip())


load_dotenv()


# ── Config ───────────────────────────────────────────────────────

SAMPLE_RATE = 16000          # Whisper expects 16 kHz
CHANNELS = 1
SILENCE_DURATION = 1.5       # Seconds of silence before auto-stop (normal speech)
SILENCE_DURATION_WHISPER = 2.5  # Longer patience when whispering
MIN_RECORD_SECS = 0.5       # Grace period before silence detection kicks in
MAX_RECORD_SECS = 120
DEBOUNCE_SECS = 0.5          # Prevent rapid hotkey toggling
CHUNK_DURATION = 30          # Seconds per streaming chunk (0 = no streaming)
NORMALIZE_TARGET_RMS = 0.1   # Target RMS when normalizing quiet audio
NORMALIZE_MAX_GAIN = 10.0    # Cap amplification to avoid blowing up noise


# ── Disable macOS system shortcuts that steal Ctrl+Shift+Space ──

def _disable_system_shortcuts():
    """Use SkyLight private API to disable shortcuts 60/61.

    macOS reserves Ctrl+Space (60) and Ctrl+Shift+Space (61) for input
    source switching.  These consume the Space key-down event at the
    system level before any Quartz event tap (including pynput) can see
    it.  We disable them here and restore on exit.
    """
    try:
        skylight = ctypes.cdll.LoadLibrary(
            "/System/Library/PrivateFrameworks/SkyLight.framework/SkyLight"
        )
        fn = skylight.SLSSetSymbolicHotKeyEnabled
        fn.argtypes = [ctypes.c_int, ctypes.c_bool]
        fn.restype = ctypes.c_int

        fn(60, False)
        fn(61, False)

        def _restore():
            try:
                fn(60, True)
                fn(61, True)
            except Exception:
                pass

        atexit.register(_restore)
    except Exception as e:
        print(f"  Warning: could not disable system shortcuts: {e}")
        print("  If Ctrl+Shift+Space doesn't work, go to")
        print("  System Settings → Keyboard → Keyboard Shortcuts → Input Sources")
        print("  and disable 'Select next input source'.")


# ── Adaptive VAD ─────────────────────────────────────────────────

class AdaptiveVAD:
    """
    Adaptive Voice Activity Detection.

    Tracks the noise floor and speech level over the course of a
    recording and computes a dynamic threshold between the two.
    Works whether you're speaking normally or whispering.
    """

    def __init__(self):
        self._rms_history: list[float] = []
        self.noise_floor = 0.0
        self.speech_level = 0.0
        self._threshold = 0.015

    @property
    def threshold(self) -> float:
        return self._threshold

    @property
    def is_whisper(self) -> bool:
        return len(self._rms_history) >= 5 and self.speech_level < 0.04

    def update(self, rms: float) -> bool:
        self._rms_history.append(rms)
        n = len(self._rms_history)
        if n < 5:
            return True

        sorted_vals = sorted(self._rms_history)
        self.noise_floor = sorted_vals[int(n * 0.20)]
        self.speech_level = sorted_vals[min(n - 1, int(n * 0.85))]

        gap = self.speech_level - self.noise_floor
        margin = max(0.003, gap * 0.20)
        self._threshold = self.noise_floor + margin

        return rms > self._threshold


# ── App ──────────────────────────────────────────────────────────

class WhisperType:
    def __init__(self, api_key: str):
        self.client = OpenAI(api_key=api_key)
        self.recording = False
        self.processing = False
        self.audio_frames: list[np.ndarray] = []
        self.pressed_keys: set = set()
        self.hotkey = {Key.ctrl, Key.shift, Key.space}
        self.last_toggle = 0.0
        self.lock = threading.Lock()
        self._frames_lock = threading.Lock()

    # ── Audio feedback ──────────────────────────────────────────

    @staticmethod
    def _play(name: str):
        sounds = {
            "start": "/System/Library/Sounds/Tink.aiff",
            "stop":  "/System/Library/Sounds/Blow.aiff",
            "done":  "/System/Library/Sounds/Glass.aiff",
            "error": "/System/Library/Sounds/Basso.aiff",
        }
        p = sounds.get(name)
        if p and os.path.exists(p):
            subprocess.Popen(
                ["afplay", p], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )

    # ── Recording ───────────────────────────────────────────────

    def _toggle(self):
        now = time.time()
        if now - self.last_toggle < DEBOUNCE_SECS:
            return
        self.last_toggle = now

        with self.lock:
            if self.processing:
                return
            if self.recording:
                self.recording = False
            else:
                self.recording = True
                self.audio_frames = []
                threading.Thread(target=self._record_loop, daemon=True).start()

    def _record_loop(self):
        self._play("start")
        print("\n  Recording... speak now (auto-stops on silence)")

        silence_t0 = None
        rec_t0 = time.time()
        last_chunk_t = time.time()
        vad = AdaptiveVAD()
        chunks_pasted = 0

        def audio_callback(indata, frames, time_info, status):
            nonlocal silence_t0
            if not self.recording:
                return
            with self._frames_lock:
                self.audio_frames.append(indata.copy())

            if time.time() - rec_t0 < MIN_RECORD_SECS:
                return

            rms = float(np.sqrt(np.mean(indata ** 2)))
            is_speech = vad.update(rms)
            patience = SILENCE_DURATION_WHISPER if vad.is_whisper else SILENCE_DURATION

            if not is_speech:
                if silence_t0 is None:
                    silence_t0 = time.time()
                elif time.time() - silence_t0 >= patience:
                    self.recording = False
            else:
                silence_t0 = None

        try:
            with sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=CHANNELS,
                dtype="float32",
                callback=audio_callback,
                blocksize=int(SAMPLE_RATE * 0.1),
            ):
                while self.recording:
                    time.sleep(0.05)
                    if time.time() - rec_t0 > MAX_RECORD_SECS:
                        print("  Max duration reached.")
                        self.recording = False
                        break

                    if (
                        CHUNK_DURATION > 0
                        and time.time() - last_chunk_t >= CHUNK_DURATION
                    ):
                        with self._frames_lock:
                            chunk = self.audio_frames[:]
                            self.audio_frames.clear()

                        if chunk:
                            last_chunk_t = time.time()
                            dur = len(np.concatenate(chunk)) / SAMPLE_RATE
                            chunks_pasted += 1
                            print(
                                f"  Streaming chunk {chunks_pasted}"
                                f" ({dur:.0f}s)..."
                            )
                            text = self._transcribe_frames(chunk)
                            if text:
                                print(f'  >> "{text}"')
                                self._paste(text, quiet=True)

        except Exception as e:
            print(f"  Recording error: {e}")
            self.recording = False
            return

        self._play("stop")

        with self._frames_lock:
            remaining = self.audio_frames[:]
            self.audio_frames.clear()

        if not remaining and chunks_pasted == 0:
            print("  (no audio captured)")
            return

        mode = "whisper" if vad.is_whisper else "normal"
        print(f"  (detected: {mode} mode, threshold: {vad.threshold:.4f})")

        if remaining:
            self.processing = True
            try:
                dur = len(np.concatenate(remaining)) / SAMPLE_RATE
                label = "final chunk" if chunks_pasted > 0 else "audio"
                print(f"  Transcribing {label} ({dur:.1f}s)...")
                text = self._transcribe_frames(remaining)
                if text:
                    print(f'  >> "{text}"')
                    self._paste(text)
                elif chunks_pasted > 0:
                    self._play("done")
                else:
                    print("  (no speech detected)")
            except Exception as e:
                print(f"  Error: {e}")
                self._play("error")
            finally:
                self.processing = False
                print("\n  Ready — press Ctrl+Shift+Space to record\n")
        else:
            self._play("done")
            print("\n  Ready — press Ctrl+Shift+Space to record\n")

    # ── Transcription ───────────────────────────────────────────

    @staticmethod
    def _normalize_audio(audio: np.ndarray) -> np.ndarray:
        rms = float(np.sqrt(np.mean(audio ** 2)))
        if rms <= 0:
            return audio
        if rms < NORMALIZE_TARGET_RMS:
            gain = min(NORMALIZE_TARGET_RMS / rms, NORMALIZE_MAX_GAIN)
            audio = audio * gain
            audio = np.clip(audio, -1.0, 1.0)
        return audio

    def _transcribe_frames(self, frames):
        audio = np.concatenate(frames)
        audio = self._normalize_audio(audio)

        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        with wave.open(tmp, "wb") as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes((audio * 32767).astype(np.int16).tobytes())
        tmp.close()

        try:
            with open(tmp.name, "rb") as f:
                text = self.client.audio.transcriptions.create(
                    model="whisper-1", file=f, response_format="text"
                )
            return (text or "").strip() or None
        finally:
            os.unlink(tmp.name)

    # ── Paste at cursor ─────────────────────────────────────────

    @staticmethod
    def _paste(text: str, quiet: bool = False):
        try:
            old_clip = subprocess.run(
                ["pbpaste"], capture_output=True, text=True
            ).stdout

            subprocess.run(["pbcopy"], input=text, text=True, check=True)
            time.sleep(0.05)

            subprocess.run(
                [
                    "osascript", "-e",
                    'tell application "System Events" to keystroke "v" using command down',
                ],
                check=True,
            )

            time.sleep(0.3)
            subprocess.run(["pbcopy"], input=old_clip, text=True)

            if not quiet:
                WhisperType._play("done")
                print("  Pasted at cursor.")
        except Exception as e:
            print(f"  Paste error: {e}")
            print(f"  (text was: {text})")

    # ── Hotkey ──────────────────────────────────────────────────

    @staticmethod
    def _norm(key):
        return {
            Key.ctrl_l: Key.ctrl, Key.ctrl_r: Key.ctrl,
            Key.shift_l: Key.shift, Key.shift_r: Key.shift,
            Key.alt_l: Key.alt, Key.alt_r: Key.alt,
            Key.cmd_l: Key.cmd, Key.cmd_r: Key.cmd,
        }.get(key, key)

    def _on_press(self, key):
        self.pressed_keys.add(self._norm(key))
        if self.hotkey <= self.pressed_keys:
            self._toggle()

    def _on_release(self, key):
        self.pressed_keys.discard(self._norm(key))

    # ── Run ─────────────────────────────────────────────────────

    def run(self):
        _disable_system_shortcuts()

        print()
        print("  WhisperType")
        print("  ───────────────────────────────────")
        print("  Hotkey:  Ctrl + Shift + Space")
        print()
        print("  Press hotkey  →  speak  →  auto-stops on silence")
        print("  Transcribed text is pasted at your cursor.")
        print("  Works in any application.")
        print()
        print("  Ctrl+C to quit.")
        print("  ───────────────────────────────────")
        print()
        print("  Ready — press Ctrl+Shift+Space to record\n")

        with keyboard.Listener(
            on_press=self._on_press, on_release=self._on_release
        ) as listener:
            try:
                listener.join()
            except KeyboardInterrupt:
                print("\n  Bye!")


# ── Entry point ──────────────────────────────────────────────────

def main():
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        print("Error: OPENAI_API_KEY not found.")
        print("Create a .env file with OPENAI_API_KEY=sk-... or export it.")
        sys.exit(1)

    wt = WhisperType(api_key)
    wt.run()


if __name__ == "__main__":
    main()
