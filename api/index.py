from __future__ import annotations

import sys
from pathlib import Path

# Add project root to sys.path so app can be imported cleanly in serverless context
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app import app

# Expose app for Vercel's Python runtime
if __name__ == "__main__":
    app.run()
