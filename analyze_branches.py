import csv, collections, sys

path = sys.argv[1] if len(sys.argv) > 1 else "logs/mcf_branches.csv"
rows = []
with open(path) as f:
    for r in csv.DictReader(f):
        if r["type"] != "2":          # conditionals only
            continue
        rows.append(r)

# drop warmup: keep the last two thirds
cut = len(rows) // 3
rows = rows[cut:]

stats = collections.defaultdict(lambda: [0, 0])   # pc -> [total, mispredicts]
for r in rows:
    s = stats[r["pc"]]
    s[0] += 1
    if r["pred"] != r["actual"]:
        s[1] += 1

total = len(rows)
total_mis = sum(v[1] for v in stats.values())
print(f"conditional branches: {total:,}")
print(f"mispredictions:       {total_mis:,}  ({total_mis/total*100:.2f}%)")
print(f"distinct branch PCs:  {len(stats):,}\n")

ranked = sorted(stats.items(), key=lambda kv: kv[1][1], reverse=True)
print(f"{'PC':<10}{'executed':>12}{'mispred':>10}{'rate':>9}{'%of all':>9}")
cum = 0
for pc, (n, m) in ranked[:15]:
    if m == 0:
        break
    cum += m
    print(f"{pc:<10}{n:>12,}{m:>10,}{m/n*100:>8.1f}%{m/total_mis*100:>8.1f}%")

print(f"\ntop 15 PCs account for {cum/total_mis*100:.1f}% of all mispredictions")

hard = [pc for pc, (n, m) in stats.items() if n >= 100 and m/n >= 0.10]
print(f"H2P branches (>=100 executions, >=10% mispredict rate): {len(hard)}")
