import csv, collections, sys

path, target_pc = sys.argv[1], sys.argv[2]
rows = [r for r in csv.DictReader(open(path))
        if r["type"] == "2" and r["pc"] == target_pc]
rows = rows[len(rows)//3:]
outcomes = [int(r["actual"]) for r in rows]
mis = sum(1 for r in rows if r["pred"] != r["actual"])

split = len(outcomes) // 2
print(f"PC {target_pc}: train {split:,} / test {len(outcomes)-split:,}")
print(f"  TAGE (whole window): {(1-mis/len(rows))*100:.1f}%\n")

for n in (2, 4, 6, 8, 12, 16, 20):
    table = collections.defaultdict(lambda: [0, 0])
    for i in range(n, split):
        table[tuple(outcomes[i-n:i])][outcomes[i]] += 1

    correct = unseen = 0
    for i in range(max(split, n), len(outcomes)):
        key = tuple(outcomes[i-n:i])
        if key in table:
            pred = 0 if table[key][0] >= table[key][1] else 1
        else:
            pred, _ = 1, unseen
            unseen += 1
        correct += (pred == outcomes[i])

    tested = len(outcomes) - max(split, n)
    print(f"  last {n:>2}: held-out accuracy {correct/tested*100:.1f}%  "
          f"({unseen:,} unseen patterns)")
