"""Write the Stage 9 exact catalog. Does not fit a learning curve."""

from __future__ import annotations

import json
from pathlib import Path

from experiments.study3_regression.stage9.diagnostic import run_catalog
from experiments.study3_regression.stage9.protocol import config_dict

OUTPUT = Path(__file__).resolve().parent / "output"


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    payload = {"config": config_dict(), "catalog": run_catalog()}
    path = OUTPUT / "catalog.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    catalog = payload["catalog"]
    print(
        f"states={len(catalog['states'])} curve_triggered={catalog['curve_triggered']} "
        f"wrote {path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
