#!/usr/bin/env python3
"""
WhisperType — Press a hotkey, speak, and text appears at your cursor.

Usage:
    python whisper_type.py              # menu bar mode (if rumps installed)
    python whisper_type.py --no-menubar # CLI-only mode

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
import queue
import numpy as np
import sounddevice as sd
import wave
from openai import OpenAI
from pynput import keyboard
from pynput.keyboard import Key

# Optional: menu bar support
try:
    import rumps
    HAS_MENUBAR = True
except ImportError:
    HAS_MENUBAR = False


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


# ── Adaptive VAD ─────────────────────────────────────────────────

class AdaptiveVAD:
    """
    Adaptive Voice Activity Detection.

    Instead of a fixed silence threshold, this tracks the noise floor
    and speech level over the course of a recording and computes a
    dynamic threshold that sits between the two.  This means it works
    whether you're speaking normally or whispering — the threshold
    calibrates to the actual audio levels observed.
    """

    def __init__(self):
        self._rms_history: list[float] = []
        self.noise_floor = 0.0
        self.speech_level = 0.0
        self._threshold = 0.015  # sensible initial guess

    @property
    def threshold(self) -> float:
        return self._threshold

    @property
    def is_whisper(self) -> bool:
        """True when the observed speech level looks like a whisper."""
        return len(self._rms_history) >= 5 and self.speech_level < 0.04

    def update(self, rms: float) -> bool:
        """Feed a new RMS value. Returns True if it looks like speech."""
        self._rms_history.append(rms)

        n = len(self._rms_history)
        if n < 5:
            # Not enough data yet — assume speech so we don't cut off early
            return True

        sorted_vals = sorted(self._rms_history)

        # Noise floor ≈ 20th percentile (the quietest frames)
        self.noise_floor = sorted_vals[int(n * 0.20)]

        # Speech level ≈ 85th percentile (the louder frames)
        self.speech_level = sorted_vals[min(n - 1, int(n * 0.85))]

        # Threshold sits just above the noise floor.
        # The margin is 20% of the gap between noise and speech,
        # with a minimum of 0.003 so we don't collapse to zero.
        gap = self.speech_level - self.noise_floor
        margin = max(0.003, gap * 0.20)
        self._threshold = self.noise_floor + margin

        return rms > self._threshold


# ── App ──────────────────────────────────────────────────────────

class WhisperType:
    def __init__(self, api_key: str, on_state_change=None):
        self.client = OpenAI(api_key=api_key)
        self.recording = False
        self.processing = False
        self.audio_frames: list[np.ndarray] = []
        self.pressed_keys: set = set()
        self.hotkey = {Key.ctrl, Key.shift, Key.space}
        self.last_toggle = 0.0
        self.lock = threading.Lock()
        self._on_state_change = on_state_change
        self._listener = None
        self._frames_lock = threading.Lock()

    def _notify(self, state, info=""):
        """Notify listener (e.g. menu bar) of state changes."""
        if self._on_state_change:
            self._on_state_change(state, info)

    # ── Audio feedback ──────────────────────────────────────────

    @staticmethod
    def _play(name: str):
        sounds = {
            "start": "/System/Library/Sounds/Pop.aiff",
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
        self._notify("recording")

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

            # Skip silence detection during the initial grace period
            if time.time() - rec_t0 < MIN_RECORD_SECS:
                return

            rms = float(np.sqrt(np.mean(indata ** 2)))
            is_speech = vad.update(rms)

            # Use longer patience when whispering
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

                    # Stream a chunk every CHUNK_DURATION seconds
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
            self._notify("idle")
            return

        self._play("stop")

        # Grab remaining frames
        with self._frames_lock:
            remaining = self.audio_frames[:]
            self.audio_frames.clear()

        if not remaining and chunks_pasted == 0:
            print("  (no audio captured)")
            self._notify("idle")
            return

        mode = "whisper" if vad.is_whisper else "normal"
        print(f"  (detected: {mode} mode, threshold: {vad.threshold:.4f})")

        # Transcribe remaining audio as the final chunk
        if remaining:
            self._notify("transcribing")
            self.processing = True
            try:
                dur = len(np.concatenate(remaining)) / SAMPLE_RATE
                label = "final chunk" if chunks_pasted > 0 else "audio"
                print(f"  Transcribing {label} ({dur:.1f}s)...")
                text = self._transcribe_frames(remaining)
                if text:
                    print(f'  >> "{text}"')
                    self._paste(text)
                    self._notify("pasted", text[:60])
                elif chunks_pasted > 0:
                    self._play("done")
                    self._notify("idle")
                else:
                    print("  (no speech detected)")
                    self._notify("idle")
            except Exception as e:
                print(f"  Error: {e}")
                self._play("error")
                self._notify("error", str(e)[:60])
            finally:
                self.processing = False
                print("\n  Ready — press Ctrl+Shift+Space to record\n")
        else:
            # Everything was already streamed as chunks
            self._play("done")
            self._notify("idle")
            print("\n  Ready — press Ctrl+Shift+Space to record\n")

    # ── Transcription ───────────────────────────────────────────

    @staticmethod
    def _normalize_audio(audio: np.ndarray) -> np.ndarray:
        """
        Normalize quiet audio (e.g. whispered speech) so Whisper gets
        a stronger signal.  Only amplifies when the RMS is below the
        target — loud recordings are left untouched.
        """
        rms = float(np.sqrt(np.mean(audio ** 2)))
        if rms <= 0:
            return audio
        if rms < NORMALIZE_TARGET_RMS:
            gain = min(NORMALIZE_TARGET_RMS / rms, NORMALIZE_MAX_GAIN)
            audio = audio * gain
            audio = np.clip(audio, -1.0, 1.0)
        return audio

    def _transcribe_frames(self, frames):
        """Normalize frames, write WAV, call Whisper, return text or None."""
        audio = np.concatenate(frames)
        audio = self._normalize_audio(audio)

        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        with wave.open(tmp, "wb") as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(2)  # 16-bit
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
            # Stash current clipboard
            old_clip = subprocess.run(
                ["pbpaste"], capture_output=True, text=True
            ).stdout

            # Copy transcription to clipboard
            subprocess.run(["pbcopy"], input=text, text=True, check=True)
            time.sleep(0.05)

            # Simulate Cmd+V via AppleScript (works in any app)
            subprocess.run(
                [
                    "osascript", "-e",
                    'tell application "System Events" to keystroke "v" using command down',
                ],
                check=True,
            )

            # Restore original clipboard
            time.sleep(0.3)
            subprocess.run(["pbcopy"], input=old_clip, text=True)

            if not quiet:
                WhisperType._play("done")
                print("  Pasted at cursor.")
        except Exception as e:
            print(f"  Paste error: {e}")
            print(f"  (text was: {text})")

    # ── Hotkey listener ─────────────────────────────────────────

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

    # ── Lifecycle ────────────────────────────────────────────────

    def start(self):
        """Start keyboard listener in background (non-blocking)."""
        self._listener = keyboard.Listener(
            on_press=self._on_press, on_release=self._on_release
        )
        self._listener.start()

    def stop(self):
        """Stop keyboard listener."""
        if self._listener:
            self._listener.stop()

    def run(self):
        """Run in CLI mode (blocking)."""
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
        self._notify("idle")

        with keyboard.Listener(
            on_press=self._on_press, on_release=self._on_release
        ) as listener:
            try:
                listener.join()
            except KeyboardInterrupt:
                print("\n  Bye!")


# ── Menu Bar ─────────────────────────────────────────────────────

if HAS_MENUBAR:

    class WhisperTypeMenuBar(rumps.App):
        """Minimal menu bar UI — shows recording state, last transcription."""

        def __init__(self):
            super().__init__("WhisperType", title="WT", quit_button="Quit")

            self._status = rumps.MenuItem("Ready")
            self._status.set_callback(None)

            self._last_text = rumps.MenuItem("")
            self._last_text.set_callback(None)

            hint = rumps.MenuItem("Ctrl+Shift+Space")
            hint.set_callback(None)

            self.menu = [self._status, self._last_text, None, hint]

            self._queue = queue.Queue()
            self._poll = rumps.Timer(self._drain_queue, 0.2)
            self._poll.start()
            self._reset_timer = None

        def on_state_change(self, state, info=""):
            """Thread-safe — can be called from any thread."""
            self._queue.put((state, info))

        def _drain_queue(self, _):
            """Runs on main thread via rumps.Timer."""
            while not self._queue.empty():
                state, info = self._queue.get_nowait()
                self._apply(state, info)

        def _apply(self, state, info):
            if self._reset_timer:
                self._reset_timer.stop()
                self._reset_timer = None

            titles = {
                "idle":         ("WT",   "Ready"),
                "recording":    ("WT ●", "Recording…"),
                "transcribing": ("WT ⟳", "Transcribing…"),
                "pasted":       ("WT ✓", "Pasted"),
                "error":        ("WT ✗", "Error"),
            }
            bar_title, status = titles.get(state, ("WT", "Ready"))
            self.title = bar_title
            self._status.title = status

            if state == "pasted" and info:
                display = info if len(info) <= 45 else info[:42] + "…"
                self._last_text.title = f"» {display}"
            elif state == "error" and info:
                self._last_text.title = f"! {info}"

            # Transient states reset back to idle after a delay
            if state in ("pasted", "error"):
                delay = 3 if state == "pasted" else 5

                def reset(timer):
                    self.title = "WT"
                    self._status.title = "Ready"
                    timer.stop()

                self._reset_timer = rumps.Timer(reset, delay)
                self._reset_timer.start()


# ── Entry point ──────────────────────────────────────────────────

def main():
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        print("Error: OPENAI_API_KEY not found.")
        print("Create a .env file with OPENAI_API_KEY=sk-... or export it.")
        sys.exit(1)

    use_menubar = HAS_MENUBAR and "--no-menubar" not in sys.argv

    if use_menubar:
        menubar = WhisperTypeMenuBar()
        wt = WhisperType(api_key, on_state_change=menubar.on_state_change)

        print()
        print("  WhisperType (menu bar mode)")
        print("  ───────────────────────────────────")
        print("  Hotkey:  Ctrl + Shift + Space")
        print("  Look for 'WT' in your menu bar.")
        print("  ───────────────────────────────────")
        print()

        wt.start()       # keyboard listener in background thread
        menubar.run()     # rumps event loop on main thread (blocks)
    else:
        wt = WhisperType(api_key)
        wt.run()          # CLI mode (blocks)


if __name__ == "__main__":
    main()
