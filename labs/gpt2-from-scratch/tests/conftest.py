import sys
from pathlib import Path

import pytest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))

DATA = LAB / "data"
HAS_VOCAB = (DATA / "vocab.json").exists() and (DATA / "merges.txt").exists()

needs_vocab = pytest.mark.skipif(not HAS_VOCAB, reason="先运行 scripts/fetch_gpt2_vocab.sh")
