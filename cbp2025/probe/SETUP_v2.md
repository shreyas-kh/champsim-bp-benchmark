# Probe v2: realistic value prediction at the gated branches

What changed from v1:
- At fetch, every value-producing instruction gets 4 predictions (last value, stride, 2-delta stride, order-2 context), made from committed state only.
- Older copies of the same instruction that are still in flight are counted, so stride extrapolates over them and context chains through them.
- Each logged routed branch stores, for each leaf (compare operand), the true value, whether it was ready in time, and the 4 predictions with confidences.
- The bench (cbp_value_bench2.py) uses the true value when ready, else a prediction. Sections:
  - A: gate + VP accuracy
  - B: relation-right rate on routed misses
  - C: per-program tables
  - D: one fixed design for all programs (online mini-tables + offline policy, leave-one-category-out and 5-fold)

## Run (inside ~/cbp2025)
    cp <kit>/probe_gate.h <kit>/patch_cbp2025_v2.py <kit>/run_cbp2.sh <kit>/cbp_value_bench2.py .
    python3 patch_cbp2025_v2.py
    make clean && make            # clean is required: the Makefile does not track probe_gate.h
    CBP_PROBE_SUMMARY=/tmp/s.json ./cbp traces/sample_int_trace.gz | grep -i mispred ; cat /tmp/s.json   # expect "version": 2 and the same miss count
    PAR=3 caffeinate -i ./run_cbp2.sh ~/cbp2025/traces 2>&1 | tee cbp_runs2.log
    python3 cbp_value_bench2.py   # writes results_cbp2/value_bench2.txt
