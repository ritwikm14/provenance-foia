import sys
from pathlib import Path

# scripts/ is not a package; make its modules importable for converter tests.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
