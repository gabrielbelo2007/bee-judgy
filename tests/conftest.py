import sys
from pathlib import Path

from hypothesis import settings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "src"))

settings.register_profile("judgy", max_examples=50, deadline=None, derandomize=True)
settings.load_profile("judgy")
