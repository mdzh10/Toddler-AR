"""Start the toddler activity segmenter in your web browser.

    python app/launch.py

On the first start this also unpacks the weight archives placed in weights/ and fetches the
HARNet5 architecture code into third_party/ssl-wearables (see app/README.md). The app is served
only to this computer (localhost); recordings are not uploaded anywhere. Press Ctrl+C in this
window to stop it.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

APP = Path(__file__).resolve().parent
REPOSITORY = APP.parent
sys.path.insert(0, str(APP))

from toddler_segmenter.setup_local import prepare  # noqa: E402  (standard library only)


def main() -> None:
    weights = Path(os.environ.get("TODDLER_AR_WEIGHTS", REPOSITORY / "weights"))
    upstream = Path(os.environ.get("TODDLER_AR_UPSTREAM", REPOSITORY / "third_party" / "ssl-wearables"))
    status = prepare(weights, upstream)
    if not status["packages"]:
        raise SystemExit(1)
    if not (status["weights"] and status["upstream"]):
        print("The app will start, but it cannot segment recordings until the items above are fixed.")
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
