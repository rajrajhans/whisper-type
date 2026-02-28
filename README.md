# WhisperType

Voice-to-text for macOS. Press **Ctrl+Shift+Space**, speak, and transcribed text is pasted at your cursor in any application. Uses OpenAI's Whisper API. Auto-stops on silence, or press the hotkey again to stop manually. Long recordings are streamed in 30-second chunks.

## Setup

Create a `.env` file with `OPENAI_API_KEY=sk-...`, then:

```bash
# Poetry
just deps && just run

# Nix (run directly)
nix run .

# Nix (install)
nix profile install .
```

Grant Accessibility permission to your terminal (System Settings → Privacy & Security → Accessibility).
