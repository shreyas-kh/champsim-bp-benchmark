import csv, collections, sys

path, target_pc = sys.argv[1], sys.argv[2]
rows = [r for r in csv.DictReader(open(path))
        if r["type"] == "2" and r["pc"] == target_pc]
cut = len(rows)//3
rows = rows[cut:]

outcomes = [int(r["actual"]) for r in rows]
mis = sum(1 for r in rows if r["pred"] != r["actual"])
base = max(sum(outcomes), len(outcomes)-sum(outcomes)) / len(outcomes)

print(f"PC {target_pc}: {len(rows):,} executions")
print(f"  always-majority baseline : {base*100:.1f}%")
print(f"  TAGE actual              : {(1-mis/len(rows))*100:.1f}%\n")

print("LOCAL history (this branch's own previous outcomes):")
for n in (2, 4, 6, 8, 12, 16, 20):
    table = collections.defaultdict(lambda: [0, 0])
    for i in range(n, len(outcomes)):
        key = tuple(outcomes[i-n:i])
        table[key][outcomes[i]] += 1
    tot = sum(sum(v) for v in table.values())
    best = sum(max(v) for v in table.values())
    print(f"  last {n:>2} outcomes: {len(table):>6,} patterns, oracle {best/tot*100:.1f}%")

print("\nLONG global history:")
for bits in (32, 40, 48, 64):
    table = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        key = int(r["ghr"], 16) & ((1 << bits) - 1) if bits < 64 else int(r["ghr"], 16)
        table[key][int(r["actual"])] += 1
    best = sum(max(v) for v in table.values())
    print(f"  last {bits:>2} GHR bits: {len(table):>6,} contexts, oracle {best/len(rows)*100:.1f}%")
