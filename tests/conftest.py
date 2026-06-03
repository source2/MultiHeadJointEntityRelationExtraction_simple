import sys
import os

# Ensure repo root is on sys.path so imports like `utils.config` work
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# Patch sys.argv before any module calls argparse.parse_args() at import time
sys.argv = [sys.argv[0]]
