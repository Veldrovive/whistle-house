"""Step 4: S1 stand-ins of the three lowest tines (2 draws) with one thing changed:
  lev<d>   the whole note d dB louder / softer (room unchanged)
  ovdb<d>  the overtone d dB louder / softer against the fundamental
  ovr<m>   the overtone's decay rate x m
-> OUT/sw_<name>.json"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402
from build import build  # noqa: E402

G = ("C4", "D4", "E4")
C = common.clips()
for d in (-15, -10, -5, 5, 10, 15):
    build("S1", gain_db={k: d for k in C}, draws=2, tag=f"sw_lev{d:+d}", groups=G)
for d in (-20, -10, -5, 5, 10):
    build("S1", draws=2, tag=f"sw_ovdb{d:+d}", ov_db_off=d, groups=G)
for m in (0.5, 2.0):
    build("S1", draws=2, tag=f"sw_ovr{m}", ov_rate_mul=m, groups=G)
