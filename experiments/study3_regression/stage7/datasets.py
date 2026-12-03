"""Load the historical real regression tables.

Synthetic Study 0 files are not loaded. Pickles are cached under this
package and are not part of the scientific result.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from experiments.study3_regression.stage7.protocol import REAL_DATASETS

CACHE = Path(__file__).resolve().parent / "cache"


def ensure_real_frames():
    """Download any missing historical table and return name -> frame."""
    import src.utils.preprocess_data as prep

    CACHE.mkdir(parents=True, exist_ok=True)
    original = prep.DATA_DIR
    prep.DATA_DIR = CACHE
    try:
        for filename in prep.REGRESSION_DATASETS:
            name = filename.replace(".csv", "")
            if name not in REAL_DATASETS:
                continue
            if not (CACHE / f"{name}.pkl").exists():
                prep.process_regression_dataset(filename)
        missing_alr = [name for name in REAL_DATASETS if not (CACHE / f"{name}.pkl").exists()]
        if missing_alr:
            prep.preprocess_alr_datasets()
    finally:
        prep.DATA_DIR = original
    frames = {}
    errors = {}
    for name in REAL_DATASETS:
        path = CACHE / f"{name}.pkl"
        if not path.exists():
            errors[name] = "download or parse produced no file"
            continue
        frame = pd.read_pickle(path).dropna()
        if "Y" not in frame.columns:
            errors[name] = "frame has no Y column"
            continue
        frames[name] = frame
    return frames, errors


def shapes(frames):
    import hashlib

    rows = []
    for name, frame in frames.items():
        features = frame.drop(columns="Y")
        rows.append(
            {
                "name": name,
                "n": int(frame.shape[0]),
                "p": int(features.shape[1]),
                "xhash": hashlib.sha1(features.to_numpy().tobytes()).hexdigest(),
            }
        )
    return rows
