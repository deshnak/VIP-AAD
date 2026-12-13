import json, sys, os
import numpy as np
from scipy import stats

RUNS = sys.argv[1]
SEEDS = [1, 2, 3]
MAX_GATES = 100.0

def load_rows(arm, k):
    d = json.load(open(os.path.join(RUNS, f"{arm}_dkankaria3_{k}", "stats.json")))
    return d["seed"], d["rows"]

def usable(r):
    # valid circuits that didn't cheat (same rules as Rishi's run_stats flags)
    return r.get("valid") and not r.get("fixed_start") and not r.get("readout_trick")

def hypervolume(points):
    # points: (error, gates); box [0,1] x [0,100]; share of the box covered by the front
    pts = sorted((e, g) for e, g in points if e < 1 and g < MAX_GATES)
    # sweep by error ascending: staircase
    area, prev_g = 0.0, MAX_GATES
    front = []
    for e, g in pts:
        if g < prev_g:
            front.append((e, g)); prev_g = g
    for i, (e, g) in enumerate(front):
        e_next = front[i + 1][0] if i + 1 < len(front) else 1.0
        area += (e_next - e) * (MAX_GATES - g)
    return area / MAX_GATES

def hv_by_gen(seed, rows, last_gen=34):
    pts = [(1 - seed["val"], seed["gates"])]
    out = []
    by_gen = {}
    for r in rows:
        by_gen.setdefault(r["gen"], []).append(r)
    for g in range(last_gen + 1):
        for r in by_gen.get(g, []):
            if usable(r):
                pts.append((1 - r["val"], r["gates"]))
        out.append(hypervolume(pts))
    return np.array(out)

summary = {}
curves = {"baseline": [], "qd": []}
for k in SEEDS:
    for arm in ["baseline", "qd"]:
        seed, rows = load_rows(arm, k)
        hv = hv_by_gen(seed, rows)
        curves[arm].append(hv)
        ok = [r for r in rows if usable(r)]
        best = max(ok, key=lambda r: r["val"])
        small = [r for r in ok if r["val"] >= seed["val"]]
        summary[(arm, k)] = dict(
            hv=hv[-1], circuits=len(rows), valid=len(ok), valid_pct=100 * len(ok) / len(rows),
            best_val=best["val"], best_gates=best["gates"],
            smallest_beating_seed=min((r["gates"] for r in small), default=None),
            dup=sum(1 for r in rows if r.get("duplicate")), max_gen=max(r["gen"] for r in rows))

for (arm, k), s in sorted(summary.items(), key=lambda x: (x[0][1], x[0][0])):
    print(arm, k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in s.items()})

base = np.array(curves["baseline"]); qd = np.array(curves["qd"])
b34, q34 = base[:, -1], qd[:, -1]
diff = q34 - b34
print("\nfinal HV baseline", b34.round(4), "qd", q34.round(4), "diff", diff.round(4))
print("paired one-sided (qd > baseline):", stats.ttest_rel(q34, b34, alternative="greater"))
print("welch one-sided:", stats.ttest_ind(q34, b34, equal_var=False, alternative="greater"))
print("wins:", int((diff > 0).sum()), "of", len(diff))
sd = diff.std(ddof=1); dz = diff.mean() / sd if sd > 0 else float("nan")
print("mean diff", diff.mean().round(4), "sd", sd.round(4), "dz", round(dz, 2))

pvals = []
for g in range(base.shape[1]):
    d = qd[:, g] - base[:, g]
    pvals.append(stats.ttest_rel(qd[:, g], base[:, g], alternative="greater").pvalue if d.std() > 0 else np.nan)
np.save("curves.npy", np.stack([base, qd]))
np.save("pvals.npy", np.array(pvals))
print("p by gen (every 5):", [round(p, 3) if p == p else None for p in pvals[::5]])
