import csv, collections, sys

path, target_pc = sys.argv[1], sys.argv[2]
rows = [r for r in csv.DictReader(open(path))
        if r["type"] == "2" and r["pc"] == target_pc]
cut = len(rows)//3
rows = rows[cut:]

taken = sum(1 for r in rows if r["actual"] == "1")
mis   = sum(1 for r in rows if r["pred"] != r["actual"])
print(f"PC {target_pc}: {len(rows):,} executions, "
      f"{taken/len(rows)*100:.1f}% taken, {mis/len(rows)*100:.1f}% mispredicted\n")

# Can the outcome be predicted from the last N bits of global history?
for bits in (4, 8, 12, 16, 24):
    table = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        key = int(r["ghr"], 16) & ((1 << bits) - 1)
        table[key][int(r["actual"])] += 1
    # best achievable accuracy: always pick the majority outcome per context
    best = sum(max(v) for v in table.values())
    print(f"  last {bits:>2} GHR bits: {len(table):>6,} contexts, "
          f"oracle accuracy {best/len(rows)*100:.1f}%")

# And from path history?
for bits in (8, 16, 24):
    table = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        key = int(r["phist"], 16) & ((1 << bits) - 1)
        table[key][int(r["actual"])] += 1
    best = sum(max(v) for v in table.values())
    print(f"  last {bits:>2} phist bits: {len(table):>5,} contexts, "
          f"oracle accuracy {best/len(rows)*100:.1f}%")
