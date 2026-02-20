"""
Convenience script to run the summarizer from the project root.

Usage (from project root):
    python3 run_summarizer.py --file examples/sample_input.txt
    python3 run_summarizer.py --text "Your long text here"
"""

import sys
from pathlib import Path

from dotenv import load_dotenv

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

# Load .env (region, optional credentials) — never overrides shell env vars
load_dotenv(PROJECT_ROOT / ".env", override=False)

from src.summarizer import main

if __name__ == "__main__":
    main()
