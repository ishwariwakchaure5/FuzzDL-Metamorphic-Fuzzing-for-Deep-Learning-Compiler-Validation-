import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))

from make_sample_model import build_model  # noqa: E402


@pytest.fixture
def sample_model():
    return build_model()
