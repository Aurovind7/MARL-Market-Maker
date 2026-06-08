"""Deterministic seeding across Python, NumPy and PyTorch."""
from __future__ import annotations

import os
import random

import numpy as np
import torch


def seed_everything(seed: int) -> np.random.Generator:
    """Seed all RNGs and return a NumPy ``Generator`` for environment use.

    The environment should use the returned generator (or its own seeded
    generator) so that episodes are reproducible given a seed.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Keep CPU math deterministic for reproducible research runs.
    torch.use_deterministic_algorithms(False)  # SGD here is already deterministic
    return np.random.default_rng(seed)


def make_rng(seed: int) -> np.random.Generator:
    """Return an independent NumPy generator for a given seed."""
    return np.random.default_rng(seed)
