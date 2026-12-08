"""Download ESConv.json from the official repository."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import ESCONV_PATH
from src.data import download_esconv

if __name__ == "__main__":
    download_esconv()
    print(f"Saved {ESCONV_PATH} ({ESCONV_PATH.stat().st_size / 1e6:.1f} MB)")
