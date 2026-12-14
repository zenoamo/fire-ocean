"""HARU evaluation scorer demo on the same-author dev set.

SAME-AUTHOR DEV — NOT independent evaluation.  See
docs/testing/EXTERNAL_EVALUATION_PROTOCOL.md and
docs/testing/EXTERNAL_EVAL_DEV_SET.md.

Run: python examples/haru_eval_demo.py [dataset.json]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fire_ocean.haru_eval import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
