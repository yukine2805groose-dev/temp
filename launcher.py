"""Small Windows launcher for the self-contained application folder."""

import subprocess
from pathlib import Path

import sys


def main() -> None:
    app_dir = Path(sys.executable).resolve().parent
    python = app_dir / "runtime" / "python.exe"
    app_path = app_dir / "app.py"
    if not python.exists() or not app_path.exists():
        raise FileNotFoundError("The app folder is incomplete. Keep runtime and app.py beside this launcher.")

    server = subprocess.Popen(
        [str(python), "-m", "streamlit", "run", str(app_path), "--server.headless=false"],
        cwd=app_dir,
    )
    try:
        server.wait()
    except KeyboardInterrupt:
        server.terminate()
        server.wait()


if __name__ == "__main__":
    main()
