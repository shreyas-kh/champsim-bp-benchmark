#!/usr/bin/env python3
"""patch_cbp2025_v2.py: hook probe_gate.h (v2) into cond_branch_predictor_interface.cc.
Works on the original file or on one already patched with v1 (it only adds what is missing).
Run inside the cbp2025 folder after copying the v2 probe_gate.h there. Predictions are unchanged."""
import os, shutil, sys
P = 'cond_branch_predictor_interface.cc'
if not os.path.exists(P): sys.exit("run this inside the cbp2025 folder")
if 'CBPPRB02' not in open('probe_gate.h').read(): sys.exit("probe_gate.h here is not v2: copy the v2 file first")
s = open(P).read()
if not os.path.exists(P + '.bak_probe'): shutil.copy(P, P + '.bak_probe')
def rep(a, b):
    global s
    if s.count(a) != 1: sys.exit(f"STOP: anchor not found exactly once: {a!r}")
    s = s.replace(a, b)
if 'cbp_probe' not in s:   # v1 hooks
    rep('#include "my_cond_branch_predictor.h"\n', '#include "my_cond_branch_predictor.h"\n#include "probe_gate.h"\n')
    rep('    cond_predictor_impl.setup();\n', '    cond_predictor_impl.setup();\n    cbp_probe.begin();\n')
    rep('    const bool my_prediction = cond_predictor_impl.predict(seq_no, piece, pc, tage_sc_l_pred);\n',
        '    const bool my_prediction = cond_predictor_impl.predict(seq_no, piece, pc, tage_sc_l_pred);\n'
        '    cbp_probe.on_predict(seq_no, piece, pc, pred_cycle, my_prediction, cbp2016_tage_sc_l, MedConf);\n')
    rep('    const bool is_branch = is_br(_exec_info.dec_info.insn_class);\n    if(is_branch)\n    {\n        if (is_cond_br',
        '    cbp_probe.on_execute(seq_no, piece, pc, pred_dir, _exec_info, execute_cycle);\n'
        '    const bool is_branch = is_br(_exec_info.dec_info.insn_class);\n    if(is_branch)\n    {\n        if (is_cond_br')
    rep('void notify_instr_commit(uint64_t seq_no, uint8_t piece, uint64_t pc, const bool pred_dir, const ExecuteInfo& _exec_info, const uint64_t commit_cycle)\n{\n',
        'void notify_instr_commit(uint64_t seq_no, uint8_t piece, uint64_t pc, const bool pred_dir, const ExecuteInfo& _exec_info, const uint64_t commit_cycle)\n{\n'
        '    cbp_probe.on_commit(seq_no, piece, pc, _exec_info);\n')
    rep('    cond_predictor_impl.terminate();\n}', '    cond_predictor_impl.terminate();\n    cbp_probe.end();\n}')
if 'cbp_probe.on_fetch' not in s:   # v2 hook: value predictor predicts at fetch
    rep('void notify_instr_fetch(uint64_t seq_no, uint8_t piece, uint64_t pc, const uint64_t fetch_cycle)\n{\n}',
        'void notify_instr_fetch(uint64_t seq_no, uint8_t piece, uint64_t pc, const uint64_t fetch_cycle)\n{\n'
        '    cbp_probe.on_fetch(seq_no, piece, pc);\n}')
open(P, 'w').write(s)
print("patched", P, "for probe v2 -> now: make clean && make")
