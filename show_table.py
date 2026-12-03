import csv

d = {}
for r in csv.DictReader(open('results/csv/alderlake_results.csv')):
    bench = r['Benchmark'].split('_')[0].split('.')[1]
    d.setdefault(r['Predictor'], {})[bench] = r

order = ['bimodal', 'gshare', 'hashed_perceptron', 'tage_sc_l']
cols  = ['perlbench', 'gcc', 'mcf']

for metric, label in [('IPC','IPC'), ('Accuracy','Accuracy (%)'), ('MPKI','MPKI')]:
    print(f"\n  {label}")
    print("  " + "┌" + "─"*20 + "┬" + ("─"*12 + "┬")*2 + "─"*12 + "┐")
    print(f"  │ {'Predictor':<18} │" + "".join(f" {c:>10} │" for c in cols))
    print("  " + "├" + "─"*20 + "┼" + ("─"*12 + "┼")*2 + "─"*12 + "┤")
    for p in order:
        print(f"  │ {p:<18} │" + "".join(f" {d[p][c][metric]:>10} │" for c in cols))
    print("  " + "└" + "─"*20 + "┴" + ("─"*12 + "┴")*2 + "─"*12 + "┘")
