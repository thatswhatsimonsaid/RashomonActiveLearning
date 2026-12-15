"""Lock the prespecified REALPIC tables against the figure package.

The plotting code reads these files and recomputes the same means, intervals,
and raw p-values from the trajectory cache. It does not recompute Holm
adjustments. A change to any stored estimate, interval, raw p-value, or Holm
value changes the hash below.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

TABLES = Path(__file__).resolve().parent / "realpic_expansion" / "data"

SHA256 = {
    "expansion_contrasts.csv": "d5b85aceafb341fa85f4e7138bf5bb261c1cf392c171ee7fd84958b3bd4f74a9",
    "window_descriptions.csv": "2e633ef941e58aa80045789066b893df9c1b0eff291bb24b0147ee67c448af3d",
    "label_efficiency.csv": "3a782931f27faa26023393174c0863429482b0591c3879d6f76b8a02cba1cc4f",
}

# Full-precision confirmatory primary family: head, baseline, mean, ci low, ci high, raw p, Holm.
PRIMARY = (
    ("masked", "random", 0.014160693271473417, 0.012419656033967486, 0.015901730508979348, 2.121842239352365e-18, 8.48736895740946e-18),
    ("dense", "random", 0.0020409046074768983, 0.0014661141339388022, 0.0026156950810149945, 5.9602873766855404e-09, 1.788086213005662e-08),
    ("masked", "ordinary_bootstrap", 0.000943601684777198, 0.0006154920934544762, 0.0012717112760999199, 1.3383707782632941e-06, 2.6767415565265882e-06),
    ("dense", "ordinary_bootstrap", 0.0008186897690623267, 0.0004620463031689146, 0.0011753332349557387, 7.263443300460064e-05, 7.263443300460064e-05),
)


def test_prespecified_tables_are_byte_locked():
    for name, digest in SHA256.items():
        found = hashlib.sha256((TABLES / name).read_bytes()).hexdigest()
        assert found == digest, name


def test_primary_family_estimates_intervals_and_holm_are_locked():
    import csv

    rows = [row for row in csv.DictReader((TABLES / "expansion_contrasts.csv").open()) if row["family"] == "primary"]
    assert len(rows) == 4
    for row, expected in zip(rows, PRIMARY, strict=True):
        head, baseline, mean, low, high, p_value, holm = expected
        assert row["head"] == head
        assert row["baseline"] == baseline
        assert row["method"] == "quadratic_eps0.10"
        assert float(row["mean"]) == mean
        assert float(row["ci95_low"]) == low
        assert float(row["ci95_high"]) == high
        assert float(row["p_value"]) == p_value
        assert float(row["holm"]) == holm
