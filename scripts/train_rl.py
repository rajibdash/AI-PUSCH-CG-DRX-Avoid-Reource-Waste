#!/usr/bin/env python3

"""
Train the PPO agent in nr_pusch_env. Same command line as ``train_ppo.py``.

Author: Rajib Dash
"""

import sys
from pathlib import Path

# Make the repository root importable when the script is run directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.train_ppo import main  # noqa: E402

if __name__ == "__main__":
    main()
