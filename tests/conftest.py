import sys
from pathlib import Path

# repo root on sys.path so `segmenters`, `training`, ... import from anywhere
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
