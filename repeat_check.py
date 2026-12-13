"""Where do repeated circuits come from in a QD_DEDUP run?

Usage:  python repeat_check.py path/to/global_gen_N.pkl
(use the highest N in the run's global folder)
"""
import sys
import pickle
from collections import Counter


def gene_of(entry):
    # crossover entries look like 'P:<parent2>-C:<child>'
    if entry.startswith("P:"):
        return entry.split("-C:")[1]
    return entry


def parents_of(gene, ancestry):
    genes = ancestry.get(gene, {}).get("GENES", [])
    if len(genes) < 2:
        return []
    parents = [gene_of(genes[-2])]
    if genes[-1].startswith("P:"):
        parents.append(genes[-1][2:].split("-C:")[0])
    return parents


with open(sys.argv[1], "rb") as f:
    saved = pickle.load(f)

data = dict(saved["GLOBAL_DATA_HIST"])
data.update(saved["GLOBAL_DATA"])
ancestry = saved["GLOBAL_DATA_ANCESTRY"]

fingerprint = {g: d.get("fingerprint") for g, d in data.items() if d.get("fingerprint")}
children = [g for g in fingerprint if parents_of(g, ancestry)]

same_as_parent = 0
same_as_sibling = 0
same_as_other = 0
new = 0
first_seen = {}
children_per_parent = Counter()

for g in children:
    parents = parents_of(g, ancestry)
    for p in parents:
        children_per_parent[p] += 1

for g in children:
    fp = fingerprint[g]
    parents = parents_of(g, ancestry)
    siblings = [c for c in children if c != g and set(parents_of(c, ancestry)) & set(parents)]
    if any(fingerprint.get(p) == fp for p in parents):
        same_as_parent += 1
    elif any(fingerprint[s] == fp for s in siblings):
        same_as_sibling += 1
    elif data[g].get("duplicate"):
        same_as_other += 1
    else:
        new += 1

total = len(children)
print(f"children with a fingerprint: {total}")
for label, n in [("same as own parent", same_as_parent),
                 ("same as a sibling", same_as_sibling),
                 ("same as some other older circuit", same_as_other),
                 ("new circuit", new)]:
    print(f"  {label:34s} {n:5d}  ({n / max(total, 1):.0%})")

counts = sorted(children_per_parent.values(), reverse=True)
top5 = sum(counts[:5])
print(f"\ndistinct parents used: {len(counts)}")
print(f"children from the 5 most-used parents: {top5} ({top5 / max(sum(counts), 1):.0%})")
print(f"most children from one parent: {counts[0] if counts else 0}")

archive = saved.get("QD_ARCHIVE", {})
for run, cells in archive.items():
    print(f"\nfinal archive ({run}): {len(cells)} cells filled")
