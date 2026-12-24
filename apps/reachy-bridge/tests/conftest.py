"""Make the bridge package importable from tests."""

import os
import sys
import tempfile
from pathlib import Path

# Never the real settings of whoever runs the tests.
os.environ["REACHY_PET_SETTINGS"] = f"{tempfile.mkdtemp()}/pet.json"
os.environ.pop("REACHY_PET_CALLS_ME", None)

BRIDGE_ROOT = Path(__file__).resolve().parent.parent
if str(BRIDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(BRIDGE_ROOT))
