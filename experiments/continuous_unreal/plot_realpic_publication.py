"""Compatibility entry point for the REALPIC figure package.

The figures are drawn by ``build_realpic_figures.py``. This module keeps the
previous command working.
"""

from experiments.continuous_unreal.build_realpic_figures import main

if __name__ == "__main__":
    main()
