#!/bin/bash
set -e

cd "$(dirname "$0")"

echo ""
echo "  Setting up WhisperType..."
echo ""

# Create virtual environment
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo "  Created virtual environment."
fi

# Activate and install
source venv/bin/activate
pip install -q -r requirements.txt
echo "  Dependencies installed."

echo ""
echo "  Setup complete!"
echo ""
echo "  IMPORTANT — Grant these macOS permissions:"
echo "    1. Accessibility: System Settings → Privacy & Security → Accessibility"
echo "       → Enable your terminal app (Terminal, iTerm2, etc.)"
echo "    2. Microphone: Will be prompted automatically on first use."
echo ""
echo "  To run:"
echo "    source venv/bin/activate && python whisper_type.py"
echo ""
