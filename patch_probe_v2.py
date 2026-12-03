#!/usr/bin/env python3
"""
patch_probe_v2.py: adds a per-prediction "probe" log of TAGE-SC-L internals,
plus TAGE table-entry ownership tracking, to branch/tage_sc_l/tage_sc_l.cc.

Run from ~/champsim_tage_new:   python3 patch_probe_v2.py

What it changes (all additive, inert unless CHAMPSIM_BRANCH_BIN is set):
  1. A packed 44-byte record type (tp_rec) near the top of the file.
  2. Two read-only accessor methods inside the predictor class:
       tp_fill()  copies TAGE/SC/loop internals of the prediction just made
       tp_tags()  lists the tagged entries this branch indexes, with their tags
     Being member functions, they resolve names whether the original code keeps
     them as class members or as file-scope globals.
  3. A probe logger that, around UpdatePredictor():
       - snapshots the internals before the update
       - detects TAGE allocations (an indexed entry whose tag changed)
       - remembers which branch PC allocated each entry ("owner")
       - flags when a branch's previous provider entry was taken over by another PC
  4. TAGE_SCALE macro on LOGG/LOGB, so build_variants.sh can make a big-TAGE binary.

A backup is written to tage_sc_l.cc.bak_probe the first time.
"""
import re, shutil, os, sys

P = 'branch/tage_sc_l/tage_sc_l.cc'
if not os.path.exists(P):
    sys.exit(f"{P} not found: run this from ~/champsim_tage_new")
src = open(P).read()
if 'TP_PROBE_V2' in src:
    sys.exit("already patched (TP_PROBE_V2 marker found); restore tage_sc_l.cc.bak_probe to re-run")
if not os.path.exists(P + '.bak_probe'):
    shutil.copy(P, P + '.bak_probe')

def rep(old, new, what):
    global src
    n = src.count(old)
    if n != 1:
        sys.exit(f"STOP: anchor for '{what}' found {n} times (need exactly 1). Send me this message.\nanchor: {old!r}")
    src = src.replace(old, new)

# ---------------------------------------------------------------- 1. record type
rec = r'''#include "tage_sc_l.h"

// ---- TP_PROBE_V2: per-prediction TAGE-SC-L internals for branch classification ----
#include <cstdint>
#include <cstdio>
#pragma pack(push, 1)
struct tp_rec {
  uint32_t seq;       // index of this conditional branch since measuring started
  uint32_t instr;     // fetched-instruction count when it was predicted
  uint64_t pc;
  uint64_t stolen_by; // PC that took over this branch's previous provider entry (0 = none)
  uint64_t victim_pc; // first PC whose entry this branch's allocation replaced (0 = none/unknown)
  int16_t lsum;       // statistical-corrector sum
  int16_t thres;      // statistical-corrector threshold
  int8_t prov_ctr;    // provider (longest-match) entry counter
  int8_t alt_ctr;     // alternate entry counter (0 if alt is the bimodal table)
  uint8_t prov_u;     // provider useful bits
  uint8_t hitbank;    // provider bank (0 = bimodal fallback)
  uint8_t altbank;    // alternate bank
  uint8_t n_alloc;    // entries this branch allocated on update
  uint16_t flags;     // see FLAG_* in read_probe.py
};
struct tp_lite {       // CHAMPSIM_PROBE_LITE=1: just enough to compare two runs
  uint32_t pc_lo;
  uint16_t flags;
};
#pragma pack(pop)
static_assert(sizeof(tp_rec) == 44, "tp_rec must be 44 bytes");
static_assert(sizeof(tp_lite) == 6, "tp_lite must be 6 bytes");
// ---- end TP_PROBE_V2 record type ----'''
rep('#include "tage_sc_l.h"', rec, 'include tage_sc_l.h')

# ---------------------------------------------------------------- 2. accessors in the class
acc = r'''
public:
  // ---- TP_PROBE_V2 accessors. Read-only: they never change predictor state. ----
  void tp_fill(tp_rec& r, const void*& prov)
  {
    r.hitbank = (uint8_t)HitBank;
    r.altbank = (uint8_t)AltBank;
    prov = nullptr;
    if (HitBank > 0) {
      prov = (const void*)&gtable[HitBank][GI[HitBank]];
      r.prov_ctr = (int8_t)gtable[HitBank][GI[HitBank]].ctr;
      r.prov_u = (uint8_t)gtable[HitBank][GI[HitBank]].u;
    }
    if (AltBank > 0)
      r.alt_ctr = (int8_t)gtable[AltBank][GI[AltBank]].ctr;
    int l = LSUM, t = THRES;
    r.lsum = (int16_t)(l > 32767 ? 32767 : (l < -32768 ? -32768 : l));
    r.thres = (int16_t)(t > 32767 ? 32767 : (t < -32768 ? -32768 : t));
    uint16_t f = 0;
    f |= (uint16_t)(tage_pred ? 1 : 0) << 2;
    f |= (uint16_t)(LongestMatchPred ? 1 : 0) << 3;
    f |= (uint16_t)(alttaken ? 1 : 0) << 4;
    f |= (uint16_t)(pred_inter ? 1 : 0) << 5;
    f |= (uint16_t)(((WITHLOOP >= 0) && LVALID) ? 1 : 0) << 6;
    f |= (uint16_t)(predloop ? 1 : 0) << 7;
    f |= (uint16_t)(HighConf ? 1 : 0) << 8;
    f |= (uint16_t)(MedConf ? 1 : 0) << 9;
    f |= (uint16_t)(LowConf ? 1 : 0) << 10;
    r.flags = f;
  }
  int tp_tags(const void** ptr, uint32_t* tag)
  {
    int n = 0;
    for (int i = 1; i <= NHIST; i++)
      if (NOSKIP[i]) {
        ptr[n] = (const void*)&gtable[i][GI[i]];
        tag[n] = (uint32_t)gtable[i][GI[i]].tag;
        n++;
      }
    return n;
  }
  // ---- end TP_PROBE_V2 accessors ----
} predictor;'''
rep('\n} predictor;', acc, 'end of predictor class')

# ---------------------------------------------------------------- 3. the probe logger
probe = r'''branch_logger champsim_branch_log;

// ---- TP_PROBE_V2 logger: CHAMPSIM_BRANCH_BIN=<path> (CHAMPSIM_PROBE_LITE=1 for 6-byte records) ----
struct tage_probe {
  std::FILE* f = nullptr;
  bool active = false, lite = false;
  uint32_t seq = 0;
  unsigned long long allocations = 0, steals = 0, written = 0;
  std::unordered_map<const void*, uint64_t> owner;      // tagged entry -> PC that allocated it
  std::unordered_map<uint64_t, const void*> last_prov;  // PC -> entry that provided its last prediction
  tp_rec cur{};
  const void* prov = nullptr;
  const void* ptr_before[NHIST + 1];
  uint32_t tag_before[NHIST + 1];
  int n_before = 0;

  void init()
  {
    const char* p = std::getenv("CHAMPSIM_BRANCH_BIN");
    if (p == nullptr)
      return;
    f = std::fopen(p, "wb");
    if (f == nullptr)
      return;
    lite = std::getenv("CHAMPSIM_PROBE_LITE") != nullptr;
    std::fwrite(lite ? "TPV2LITE" : "TPV2FULL", 1, 8, f);
    active = true;
  }

  // Call just before UpdatePredictor(): internals still describe this prediction.
  void before_update(uint64_t pc, bool taken, bool final_pred)
  {
    if (!active)
      return;
    cur = tp_rec{};
    predictor.tp_fill(cur, prov);
    cur.pc = pc;
    cur.flags |= (uint16_t)((taken ? 1 : 0) | ((final_pred ? 1 : 0) << 1));
    auto lp = last_prov.find(pc);
    if (lp != last_prov.end() && lp->second != nullptr) {
      auto o = owner.find(lp->second);
      if (o != owner.end() && o->second != pc) {
        cur.flags |= (uint16_t)(1u << 11); // lost_entry
        cur.stolen_by = o->second;
        ++steals;
      }
    }
    if (prov != nullptr) {
      auto o = owner.find(prov);
      if (o != owner.end())
        cur.flags |= (uint16_t)(o->second == pc ? (1u << 13) : (1u << 12)); // provider_self / provider_shared
    }
    n_before = predictor.tp_tags(ptr_before, tag_before);
  }

  // Call just after UpdatePredictor(): detect allocations, then write the record.
  void after_update(uint64_t pc)
  {
    if (!active)
      return;
    const void* ptr_after[NHIST + 1];
    uint32_t tag_after[NHIST + 1];
    int n = predictor.tp_tags(ptr_after, tag_after);
    for (int k = 0; k < n && k < n_before; k++) {
      if (ptr_after[k] == ptr_before[k] && tag_after[k] != tag_before[k]) {
        uint64_t& o = owner[ptr_after[k]];
        if (cur.n_alloc == 0)
          cur.victim_pc = o;
        if (cur.n_alloc < 255)
          cur.n_alloc++;
        o = pc;
        ++allocations;
      }
    }
    last_prov[pc] = prov;
    if (champsim_branch_log.instr > champsim_branch_log.skip) {
      cur.seq = seq++;
      cur.instr = (uint32_t)champsim_branch_log.instr;
      if (lite) {
        tp_lite r{(uint32_t)pc, cur.flags};
        std::fwrite(&r, sizeof r, 1, f);
      } else {
        std::fwrite(&cur, sizeof cur, 1, f);
      }
      ++written;
    }
  }

  ~tage_probe()
  {
    if (f != nullptr) {
      std::fclose(f);
      std::fprintf(stderr, "[probe] records=%llu allocations=%llu entry_takeovers=%llu entries_tracked=%zu\n", written, allocations, steals,
                   owner.size());
    }
  }
};

tage_probe tage_probe_log;
// ---- end TP_PROBE_V2 logger ----'''
rep('branch_logger champsim_branch_log;', probe, 'branch_logger instance')

rep('void tage_sc_l::initialize_branch_predictor() { champsim_branch_log.init(); }',
    'void tage_sc_l::initialize_branch_predictor()\n{\n  champsim_branch_log.init();\n  tage_probe_log.init();\n}',
    'initialize_branch_predictor')

upd = '    predictor.UpdatePredictor(ip.to<uint64_t>(), branch_type, taken, was_predicted_taken, branch_target.to<uint64_t>());'
rep(upd,
    '    tage_probe_log.before_update(ip.to<uint64_t>(), taken, was_predicted_taken);\n' + upd +
    '\n    tage_probe_log.after_update(ip.to<uint64_t>());',
    'UpdatePredictor call')

# ---------------------------------------------------------------- 4. TAGE_SCALE
m = re.search(r'^#define LOGG\s+10\b.*$', src, re.M)
b = re.search(r'^#define LOGB\s+13\b.*$', src, re.M)
if not m or not b:
    sys.exit("STOP: '#define LOGG 10' or '#define LOGB 13' not found. Send me: grep -n 'define LOGG\\|define LOGB' " + P)
src = src.replace(m.group(0),
    '#ifndef TAGE_SCALE\n#define TAGE_SCALE 0 // TP_PROBE_V2: build_variants.sh sets 4 for a 16x-larger TAGE\n#endif\n'
    '#define LOGG (10 + TAGE_SCALE) /* logsize of the banks in the tagged TAGE tables */', 1)
src = src.replace(b.group(0), '#define LOGB (13 + TAGE_SCALE) // log of number of entries in bimodal predictor', 1)

open(P, 'w').write(src)
print("patched OK:", P)
print("next: ./build_variants.sh")
