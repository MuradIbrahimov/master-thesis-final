import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
LOCAL = ROOT / "data/events"
OUT = ROOT / "results/events"
sys.path.insert(0, str(ROOT / "code/machine_learning"))
from ml_design import stage17_save


def save(frame, name, local=False):
    stage17_save(frame, (LOCAL if local else OUT) / f"{name}.csv")
