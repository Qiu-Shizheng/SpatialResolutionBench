"""Write a deterministic synthetic map for the command line tutorial."""

from pathlib import Path
import numpy as np

row, col = np.indices((12, 12)).reshape(2, -1)
coords = np.column_stack((row, col))
signal = np.column_stack((np.sin(row / 2), np.cos(col / 3), (col > 6) * 2.0))
rng = np.random.default_rng(4)
observed = signal + rng.normal(0, 0.2, signal.shape)
predicted = signal + rng.normal(0, 0.5, signal.shape)
Path("out").mkdir(exist_ok=True)
np.savez("out/maps.npz", coords=coords, observed=observed, predicted=predicted)
