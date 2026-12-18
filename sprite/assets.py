"""Resolve local checkouts without installing or modifying them."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
XMIMIC = Path(os.getenv("XMIMIC_ROOT", ROOT.parent / "xmimic-open-sprite")).expanduser()
sys.path.insert(0, str(XMIMIC))
from xmimic.mac.opensprite import clips, robot, scene
from xsoma.opensprite import engine

BANKS = {"lafan40": ROOT / "data/lafan40/opensprite.npz",
         "funk": XMIMIC / "results/opensprite/pocket-funk/reference.npz",
         "nine": XMIMIC / "data/opensprite.npz"}
