"""Do the MAP-Elites map axes (2-qubit gates, depth) just track accuracy?

Reads every <gene>_metrics.json in a results folder and prints:
  - Spearman correlation of each axis with validation accuracy
  - how the axes relate to each other and to gate count (objective 2)
  - the 6x6 map: circuits per cell and best validation accuracy per cell

Usage: python axis_check.py path/to/sota/QuantumVQC/results
"""
import sys
import glob
import json
import os

import numpy as np
from scipy.stats import spearmanr

GRID = 6
GATE_RANGE = (0, 24)
DEPTH_RANGE = (0, 24)


def cell_index(value, lo, hi):
    idx = int((value - lo) / (hi - lo) * GRID)
    return min(max(idx, 0), GRID - 1)


def strength(rho):
    if abs(rho) >= 0.7:
        return "strong"
    if abs(rho) >= 0.3:
        return "moderate"
    return "weak"


rows = []
for path in glob.glob(os.path.join(sys.argv[1], "*_metrics.json")):
    with open(path) as f:
        m = json.load(f)
    # skip dedup skips and anything that never got a validation score
    if m.get("duplicate") or "val_acc_mean" not in m:
        continue
    two_qubit = m.get("nonlocal_gate_count", m.get("two_qubit_gate_count"))
    rows.append((two_qubit, m["depth"], m["gate_count"], m["val_acc_mean"]))

if len(rows) < 10:
    sys.exit(f"only {len(rows)} scored circuits found, check the folder path")

rows = np.array(rows, dtype=float)
two_qubit, depth, gates, val_acc = rows.T
print(f"scored circuits: {len(rows)}\n")

print("Spearman correlation (rho)")
pairs = [
    ("2-qubit gates vs val accuracy", two_qubit, val_acc),
    ("depth vs val accuracy", depth, val_acc),
    ("2-qubit gates vs depth", two_qubit, depth),
    ("depth vs total gate count", depth, gates),
]
for label, a, b in pairs:
    rho, p = spearmanr(a, b)
    print(f"  {label:32s} rho = {rho:+.2f}  ({strength(rho)}, p = {p:.3g})")

counts = np.zeros((GRID, GRID), dtype=int)
best = np.full((GRID, GRID), np.nan)
for g, d, _, acc in rows:
    i, j = cell_index(g, *GATE_RANGE), cell_index(d, *DEPTH_RANGE)
    counts[i, j] += 1
    best[i, j] = acc if np.isnan(best[i, j]) else max(best[i, j], acc)

print(f"\ncells with at least one circuit: {(counts > 0).sum()} / {GRID * GRID}")
print("\nbest val accuracy per cell (rows = 2-qubit gate bins, cols = depth bins, '  -  ' = empty)")
header = "".join(f"{f'd{j}':>7s}" for j in range(GRID))
print(f"{'':6s}{header}")
for i in range(GRID):
    cells = "".join(f"{best[i, j]:7.2f}" if counts[i, j] else "    -  " for j in range(GRID))
    print(f"{f'g{i}':6s}{cells}")

print("\ncircuits per cell")
print(f"{'':6s}{header}")
for i in range(GRID):
    print(f"{f'g{i}':6s}" + "".join(f"{counts[i, j]:7d}" for j in range(GRID)))

out_of_range = ((two_qubit > GATE_RANGE[1]) | (depth > DEPTH_RANGE[1])).sum()
print(f"\ncircuits past the map's top edge (clamped into the last bin): {out_of_range}")
