import os
import subprocess
import sys
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
GUI_PATH = BASE_DIR / "face_recognization" / "face.py"


def main():
    subprocess.run([sys.executable, str(GUI_PATH)], cwd=BASE_DIR, check=False)


if __name__ == "__main__":
    main()
