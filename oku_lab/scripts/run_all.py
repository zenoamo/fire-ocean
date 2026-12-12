"""Run every OKU benchmark implemented in this revision.

Phase 1 implements the reservoir benchmark. This entry point runs the
reservoir scale profile.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from oku_lab.scripts.run_scale import main


if __name__ == "__main__":
    raise SystemExit(main())
