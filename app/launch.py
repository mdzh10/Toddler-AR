"""Start the toddler activity segmenter in your web browser.

    python app/launch.py

The app is served only to this computer (localhost); recordings are not uploaded anywhere.
Press Ctrl+C in this window to stop it.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

APP = Path(__file__).resolve().parent


def main() -> None:
    command = [
        sys.executable, "-m", "streamlit", "run", str(APP / "streamlit_app.py"),
        "--server.address", "localhost",          # not reachable from other computers
        "--server.maxUploadSize", "2048",         # MB
        "--browser.gatherUsageStats", "false",
        "--theme.base", "light",
        "--theme.primaryColor", "#1f5f8b",
        "--client.toolbarMode", "minimal",       # no "Deploy" button
        *sys.argv[1:],
    ]
    raise SystemExit(subprocess.call(command))


if __name__ == "__main__":
    main()
