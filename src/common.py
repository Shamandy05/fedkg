"""Shared constants and helpers used by every experiment script."""
from __future__ import annotations
import os, random, warnings
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("FEDKG_OUT", ROOT / "results"))
FIG = ROOT / "figures"
TRAIN, HELD = ["FD001", "FD002", "FD003"], "FD004"   # FD004 = held-out factory, never trained on

warnings.filterwarnings("ignore", message=".*Secure RNG.*")
warnings.filterwarnings("ignore", message=".*Optimal order is the largest alpha.*")
warnings.filterwarnings("ignore", message=".*full_backward_hook.*")
warnings.filterwarnings("ignore", message=".*Redirects are currently not supported.*")


def setup_torch():
    """Thread count from FEDKG_THREADS (default 4), deterministic CPU kernels. Returns device."""
    import torch
    torch.set_num_threads(int(os.environ.get("FEDKG_THREADS", "4")))
    return "cuda" if torch.cuda.is_available() else "cpu"


def seed_all(seed: int):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def append_rows(path: Path, rows: list[dict]):
    """Append result rows to a CSV (creates it with a header). Lets long sweeps resume after a crash."""
    import pandas as pd
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)


def done_keys(path: Path, cols: list[str]) -> set[tuple]:
    """Set of key tuples already present in a results CSV (for resuming)."""
    import pandas as pd
    if not path.exists():
        return set()
    df = pd.read_csv(path)
    return set(map(tuple, df[cols].astype(str).values.tolist()))
