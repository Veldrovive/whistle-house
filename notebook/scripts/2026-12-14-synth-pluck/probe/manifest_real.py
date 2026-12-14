"""Manifest of the 92 real single-note clips -> OUT/real.json (key = recording id)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402

C = common.clips()
entries = [
    {
        "key": rid,
        "id": rid,
        "audio": f"rec:{rid}",
        "onset": c["note"]["onset"],
        "hz": c["note"]["hz"],
        "known": [t["hz"] for t in c["rest"]],
    }
    for rid, c in sorted(C.items())
]
(common.OUT / "real.json").write_text(json.dumps(entries, indent=1))
print(len(entries))
