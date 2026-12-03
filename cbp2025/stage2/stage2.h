// stage2.h: online stage-2 predictor on top of TAGE-SC-L. Compiled only with -DSTAGE2 (make STAGE2=1).
//
// 1. Gate (probe_gate.h, unchanged): 32 hard branches, trained on TAGE's own mispredictions.
//    Routed = active and (TAGE not high-confidence or missed in its last 8 executions).
// 2. Leaf values: at commit we learn, per gated branch, which static instructions produce its
//    "leaves" (the compare operands of the flag setter, or the branch's own source registers).
//    Only those producers are tracked by the value predictor. At prediction time a leaf is
//      exact      if its youngest fetched instance has executed, or every instance has committed
//      predicted  otherwise: last committed value + 2-delta stride * instances still in flight
//    Producers are keyed by (pc, piece), so the pieces of one instruction do not collide.
// 3. Direction table indexed by (branch, TAGE prediction, predicted relation of the leaves).
//    Relation for two leaves: signed order x unsigned order x (a & b == 0), 18 codes.
//    For one leaf: a 5-bit hash of its value (0 has its own code).
// 4. Confidence table (128 states: TAGE confidence, direction strength, leaf confidence,
//    missed recently). Trained only when stage 2 and TAGE disagree: +1 when stage 2 was right,
//    -1 when TAGE was right. Override TAGE only when the counter is >= S2_THRESH, i.e. where
//    stage 2 has been winning the disagreements (P(TAGE wrong | state) > 0.5).
//
// Timing: the simulator delivers every execute/commit event with cycle <= fetch cycle before it
// fetches and predicts, so all state read at prediction time is legitimately available then.
// TAGE-SC-L is not affected by the override: it is updated with its own prediction.
// Not counted in the budget (per CBP2025 rules on checkpoints): the per in-flight branch record.
#pragma once
#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <unordered_map>
#include <vector>
#include "lib/sim_common_structs.h"
#include "probe_gate.h"

#ifndef S2_THRESH
#define S2_THRESH 4
#endif

namespace s2 {

constexpr int NREG = 66, RFFLAGS_REG = 64, RFZERO_REG = 65;
constexpr int VP_LOG = 9, VP_TAG_BITS = 16;            // 512-entry leaf value predictor
constexpr int KEY_BITS = VP_LOG + VP_TAG_BITS;          // a producer is named by VP index + tag
constexpr int BI_LOG = 6, BI_TAG_BITS = 16;             // 64-entry branch -> leaves table
constexpr int DIR_LOG = 12, DIR_TAG_BITS = 10, DIR_CTR_BITS = 3;   // 4096-entry direction table
constexpr int CONF_LOG = 7, CONF_CTR_BITS = 7;          // 128-state confidence table
constexpr int DIR_MAX = (1 << (DIR_CTR_BITS - 1)) - 1, DIR_MIN = -(1 << (DIR_CTR_BITS - 1));
constexpr int CONF_MAX = (1 << (CONF_CTR_BITS - 1)) - 1, CONF_MIN = -(1 << (CONF_CTR_BITS - 1));

// ---------------------------------------------------------------- storage (bits)
constexpr uint64_t SRC_BITS = 1 + 1 + KEY_BITS;                               // valid, zero-reg, key
constexpr int INFLIGHT_BITS = 10, GEN_BITS = 8, WINDOW = 1024;   // the simulator's window is 1024 uops
constexpr uint64_t VPE_BITS = 1 + VP_TAG_BITS + 64 + 32 + 32 + 3 + INFLIGHT_BITS + 16 + 1 + 64 + 1 + GEN_BITS;
//                            valid tag last stride lastdelta conf inflight fetch_id ready exec_val seen generation
constexpr uint64_t MARK_BITS = (uint64_t)WINDOW * (1 + GEN_BITS);           // per in-flight uop: counted? + generation
constexpr uint64_t BIE_BITS = 1 + BI_TAG_BITS + 1 + 2 + 2 * SRC_BITS;       // valid tag flags n leaves
constexpr uint64_t GATE_BITS = probe::GATE_N * (64 + 8 + 8 + 1)              // full-PC tag, ctr, hist, valid
                             + 4 * probe::GATE_N * (64 + 8)                   // candidate filter
                             + 16;                                            // aging counter (mod 65536)
constexpr uint64_t VP_BITS = (1ull << VP_LOG) * VPE_BITS;
constexpr uint64_t BI_BITS = (1ull << BI_LOG) * BIE_BITS;
constexpr uint64_t CRF_BITS = NREG * SRC_BITS + 2 * SRC_BITS + 2;            // committed producers + flag setter's sources
constexpr uint64_t DIR_BITS = (1ull << DIR_LOG) * (1 + DIR_TAG_BITS + DIR_CTR_BITS);
constexpr uint64_t CONF_BITS = (1ull << CONF_LOG) * CONF_CTR_BITS;
constexpr uint64_t TOTAL_BITS = GATE_BITS + VP_BITS + MARK_BITS + BI_BITS + CRF_BITS + DIR_BITS + CONF_BITS;
static_assert(TOTAL_BITS <= 128ull * 1024 * 8, "stage 2 exceeds the 128 KB budget for added components");

static inline uint32_t pkey(uint64_t pc, uint8_t piece) {
  return (uint32_t)(probe::mix(pc ^ ((uint64_t)piece << 59)) & ((1u << KEY_BITS) - 1));
}
static inline uint32_t vidx(uint32_t k) { return k & ((1u << VP_LOG) - 1); }
static inline uint16_t vtag(uint32_t k) { return (uint16_t)(k >> VP_LOG); }

struct Src { bool valid = false, zero = false; uint32_t key = 0; };
struct VPE {
  bool valid = false, seen = false, ready = false;
  uint16_t tag = 0, fetch_id = 0;
  uint64_t last = 0, exec_val = 0;
  int32_t stride = 0, lastdelta = 0;
  uint8_t conf = 0, gen = 0;
  uint16_t inflight = 0;     // counted fetches of this entry's producer not yet committed
};
struct BIE { bool valid = false, flags = false; uint16_t tag = 0; uint8_t n = 0; Src leaf[2]; };
struct DirE { bool valid = false; uint16_t tag = 0; int8_t ctr = 0; };
struct Info {
  bool tage = false, active = false, routed = false, has_ctx = false, dir_hit = false, dpred = false, over = false;
  uint32_t didx = 0; uint16_t dtag = 0; uint8_t cidx = 0;
};

struct Stage2 {
  probe::Gate gate;
  std::vector<VPE> vp = std::vector<VPE>(1u << VP_LOG);
  std::vector<BIE> bi = std::vector<BIE>(1u << BI_LOG);
  std::vector<DirE> dir = std::vector<DirE>(1u << DIR_LOG);
  std::vector<int8_t> conf = std::vector<int8_t>(1u << CONF_LOG, 0);
  Src crf[NREG];
  Src flag_src[2]; uint8_t flag_n = 0;
  std::unordered_map<uint64_t, Info> inflight_br;     // checkpoint per in-flight conditional branch
  // In-flight marks: a commit decrements a counter only if its fetch incremented that same entry
  // allocation. Without this, copies fetched before an entry was allocated (or while it was
  // saturated) would decrement it at commit and the counter would undercount for good.
  std::unordered_map<uint64_t, uint8_t> counted;      // uid -> generation of the entry it was counted in
  uint8_t gen_ctr = 0;
  uint64_t n_cond = 0, n_routed = 0, n_ctx = 0, n_hit = 0, n_disagree = 0, n_over = 0, n_over_right = 0,
           n_tage_miss = 0, n_final_miss = 0;
  // run-time switches (environment):
  //   S2_NO_OVERRIDE=1   never override TAGE (everything else runs and learns as usual)
  //   S2_WARMUP=<n>      count statistics only after n committed instructions (same rule as the probe)
  //   S2_SUMMARY=<path>  also write the statistics as JSON
  bool no_override = false; uint64_t warmup = 0, committed = 0, measured_instr = 0; const char* summary = nullptr;

  void setup() {
    no_override = std::getenv("S2_NO_OVERRIDE") != nullptr;
    if (const char* w = std::getenv("S2_WARMUP")) warmup = std::strtoull(w, nullptr, 10);
    summary = std::getenv("S2_SUMMARY");
    std::printf("STAGE2 storage (bits): gate %llu, leaf VP %llu, in-flight marks %llu, branch leaves %llu, committed dataflow %llu, "
                "direction %llu, confidence %llu, total %llu = %.2f KB (budget for added components: 128 KB)\n",
                (unsigned long long)GATE_BITS, (unsigned long long)VP_BITS, (unsigned long long)MARK_BITS, (unsigned long long)BI_BITS,
                (unsigned long long)CRF_BITS, (unsigned long long)DIR_BITS, (unsigned long long)CONF_BITS,
                (unsigned long long)TOTAL_BITS, TOTAL_BITS / 8192.0);
  }

  VPE* vp_find(uint32_t k) { VPE& e = vp[vidx(k)]; return (e.valid && e.tag == vtag(k)) ? &e : nullptr; }
  static uint64_t bhash(uint64_t pc) { return probe::mix(pc ^ 0x5bd1e995ull); }
  BIE* bi_find(uint64_t pc) {
    const uint64_t h = bhash(pc); BIE& b = bi[h & ((1u << BI_LOG) - 1)];
    return (b.valid && b.tag == (uint16_t)(h >> BI_LOG)) ? &b : nullptr;
  }

  // value of one leaf at prediction time. -1 = unknown, 0..2 = predicted (low/mid/high confidence), 3 = exact
  int leaf_value(const Src& s, uint64_t& v) {
    if (!s.valid) return -1;
    if (s.zero) { v = 0; return 3; }
    const VPE* e = vp_find(s.key);
    if (!e || !e->seen) return -1;
    if (e->ready) { v = e->exec_val; return 3; }
    if (e->inflight == 0) { v = e->last; return 3; }
    v = e->last + (uint64_t)((int64_t)e->stride * (int64_t)e->inflight);
    return e->conf >= 6 ? 2 : (e->conf >= 2 ? 1 : 0);
  }

  // predicted relation of the leaves (6 bits) and the weakest leaf confidence (2 bits)
  bool context(uint64_t pc, uint8_t& ctx, uint8_t& lvl) {
    const BIE* b = bi_find(pc);
    if (!b || b->n == 0) return false;
    uint64_t v[2] = {0, 0}; int l[2] = {3, 3};
    for (int j = 0; j < b->n; j++) if ((l[j] = leaf_value(b->leaf[j], v[j])) < 0) return false;
    lvl = (uint8_t)std::min(l[0], l[1]);
    if (b->n == 2) {
      const int sg = (int64_t)v[0] < (int64_t)v[1] ? 0 : (v[0] == v[1] ? 1 : 2);
      const int un = v[0] < v[1] ? 0 : (v[0] == v[1] ? 1 : 2);
      ctx = (uint8_t)((sg * 3 + un) * 2 + ((v[0] & v[1]) == 0));
    } else {
      ctx = (uint8_t)(32 | (v[0] == 0 ? 0 : 1 + probe::mix(v[0]) % 31));
    }
    return true;
  }

  template <class TAGE>
  bool predict(uint64_t seq, uint8_t piece, uint64_t pc, bool tage_pred, const TAGE& t, bool medconf) {
    Info in; in.tage = tage_pred;
    in.active = gate.active(pc);
    const bool mr = gate.missed_recently(pc);
    in.routed = in.active && (!t.HighConf || mr);
    bool final_pred = tage_pred;
    uint8_t ctx = 0, lvl = 0;
    if (in.active && context(pc, ctx, lvl)) {          // stage 2 learns on every active branch, acts only on routed ones
      in.has_ctx = true;
      const uint64_t h = probe::mix(pc ^ ((uint64_t)ctx << 52) ^ ((uint64_t)tage_pred << 60));
      in.didx = (uint32_t)(h & ((1u << DIR_LOG) - 1));
      in.dtag = (uint16_t)((h >> DIR_LOG) & ((1u << DIR_TAG_BITS) - 1));
      const DirE& d = dir[in.didx];
      if (d.valid && d.tag == in.dtag) {
        in.dir_hit = true;
        in.dpred = d.ctr >= 0;
        const int strength = d.ctr >= 0 ? d.ctr : -d.ctr - 1;                              // 0..3
        const int tconf = t.HighConf ? 0 : (medconf ? 1 : (t.LowConf ? 2 : 3));
        in.cidx = (uint8_t)(tconf | (strength << 2) | (lvl << 4) | ((mr ? 1 : 0) << 6));
        if (!no_override && in.routed && in.dpred != tage_pred && conf[in.cidx] >= S2_THRESH) { final_pred = in.dpred; in.over = true; }
      }
    }
    in.over = in.over && in.routed;
    inflight_br[probe::uid(seq, piece)] = in;
    return final_pred;
  }

  // TAGE's own prediction for this branch (so TAGE's history update is exactly the baseline's)
  bool tage_pred(uint64_t seq, uint8_t piece, bool fallback) const {
    auto it = inflight_br.find(probe::uid(seq, piece));
    return it == inflight_br.end() ? fallback : it->second.tage;
  }

  void on_fetch(uint64_t seq, uint8_t piece, uint64_t pc) {
    if (VPE* e = vp_find(pkey(pc, piece))) {
      if (e->inflight < (1u << INFLIGHT_BITS) - 1) { e->inflight++; counted[probe::uid(seq, piece)] = e->gen; }
      e->fetch_id = (uint16_t)seq; e->ready = false;
    }
  }

  void on_execute(uint64_t seq, uint8_t piece, uint64_t pc, const ExecuteInfo& ei) {
    if (ei.dst_reg_value.has_value())
      if (VPE* e = vp_find(pkey(pc, piece)))
        if (e->fetch_id == (uint16_t)seq) { e->exec_val = ei.dst_reg_value.value(); e->ready = true; }
    if (!is_cond_br(ei.dec_info.insn_class)) return;
    auto it = inflight_br.find(probe::uid(seq, piece));
    if (it == inflight_br.end()) return;
    const Info in = it->second;                         // erased at commit, where the statistics are counted
    const bool taken = ei.taken.value();
    gate.resolve(pc, in.tage != taken);                 // the gate tracks TAGE's mistakes, not ours
    if (!in.has_ctx) return;
    if (in.dir_hit && in.dpred != in.tage) {            // confidence learns only from disagreements
      int8_t& c = conf[in.cidx];
      c = (int8_t)std::clamp<int>(c + (in.dpred == taken ? 1 : -1), CONF_MIN, CONF_MAX);
    }
    DirE& d = dir[in.didx];
    if (d.valid && d.tag == in.dtag) {
      d.ctr = (int8_t)std::clamp<int>(d.ctr + (taken ? 1 : -1), DIR_MIN, DIR_MAX);
    } else if (!d.valid || d.ctr == 0 || d.ctr == -1) {  // replace only weak entries
      d.valid = true; d.tag = in.dtag; d.ctr = taken ? 0 : -1;
    } else {
      d.ctr += d.ctr > 0 ? -1 : 1;                       // otherwise weaken the occupant
    }
  }

  void learn_leaves(uint64_t pc, const std::vector<uint64_t>& srcs) {
    const uint64_t h = bhash(pc);
    BIE& b = bi[h & ((1u << BI_LOG) - 1)];
    b.valid = true; b.tag = (uint16_t)(h >> BI_LOG); b.n = 0;
    b.flags = !srcs.empty() && srcs[0] == RFFLAGS_REG;
    if (b.flags) {
      for (int j = 0; j < flag_n; j++) b.leaf[b.n++] = flag_src[j];
    } else {
      for (int j = 0; j < 2 && j < (int)srcs.size(); j++) {
        const uint64_t r = srcs[j];
        Src s; if (r == RFZERO_REG) { s.valid = true; s.zero = true; } else if (r < NREG) s = crf[r];
        b.leaf[b.n++] = s;
      }
    }
    for (int j = 0; j < b.n; j++) {
      const Src& s = b.leaf[j];
      if (!s.valid || s.zero || vp_find(s.key)) continue;
      VPE& e = vp[vidx(s.key)];
      e = VPE{}; e.valid = true; e.tag = vtag(s.key); e.gen = ++gen_ctr;
    }
  }

  void count(const Info& in, bool taken) {
    const bool final_pred = in.over ? in.dpred : in.tage;
    n_cond++; n_tage_miss += in.tage != taken; n_final_miss += final_pred != taken;
    n_routed += in.routed; n_ctx += in.routed && in.has_ctx; n_hit += in.routed && in.dir_hit;
    n_disagree += in.routed && in.dir_hit && in.dpred != in.tage;
    n_over += in.over; n_over_right += in.over && in.dpred == taken;
  }

  void on_commit(uint64_t seq, uint8_t piece, uint64_t pc, const ExecuteInfo& ei) {
    const auto& srcs = ei.dec_info.src_reg_info;
    const bool measuring = committed >= warmup;
    if (ei.dec_info.insn_class != InstClass::undefInstClass && piece == 0) { committed++; measured_instr += measuring; }
    if (is_cond_br(ei.dec_info.insn_class))
      if (auto it = inflight_br.find(probe::uid(seq, piece)); it != inflight_br.end()) {
        if (measuring) count(it->second, ei.taken.value());
        inflight_br.erase(it);
      }
    if (is_cond_br(ei.dec_info.insn_class) && gate.active(pc)) learn_leaves(pc, srcs);
    const uint32_t k = pkey(pc, piece);
    VPE* e = vp_find(k);
    if (auto it = counted.find(probe::uid(seq, piece)); it != counted.end()) {
      if (e && e->gen == it->second && e->inflight) e->inflight--;
      counted.erase(it);
    }
    if (!ei.dec_info.dst_reg_info.has_value()) return;
    const uint64_t dst = ei.dec_info.dst_reg_info.value();
    if (e) {                                             // 2-delta stride training on committed values
      const uint64_t value = ei.dst_reg_value.value_or(0);
      if (e->seen) {
        e->conf = (value == e->last + (uint64_t)(int64_t)e->stride) ? (uint8_t)std::min(7, e->conf + 1) : 0;
        const int64_t dlt = (int64_t)(value - e->last);
        const int32_t d32 = (dlt >= INT32_MIN && dlt <= INT32_MAX) ? (int32_t)dlt : 0;
        if (d32 == e->lastdelta) e->stride = d32;
        e->lastdelta = d32;
      }
      e->last = value; e->seen = true;
    }
    if (dst == RFFLAGS_REG) {                            // remember who fed the flag setter
      flag_n = (uint8_t)std::min<size_t>(2, srcs.size());
      for (int j = 0; j < flag_n; j++) {
        const uint64_t r = srcs[j];
        Src s; if (r == RFZERO_REG) { s.valid = true; s.zero = true; } else if (r < NREG) s = crf[r];
        flag_src[j] = s;
      }
    }
    if (dst < NREG && dst != RFZERO_REG) { crf[dst].valid = true; crf[dst].zero = false; crf[dst].key = k; }
  }

  void end() {
    std::printf("STAGE2 cond %llu, TAGE miss %llu, final miss %llu, net %lld (%.2f%% of TAGE misses), routed %llu, "
                "with context %llu, dir hit %llu, disagreements %llu, overrides %llu (right %llu, wrong %llu), threshold %d\n",
                (unsigned long long)n_cond, (unsigned long long)n_tage_miss, (unsigned long long)n_final_miss,
                (long long)n_tage_miss - (long long)n_final_miss,
                n_tage_miss ? 100.0 * ((double)n_tage_miss - (double)n_final_miss) / (double)n_tage_miss : 0.0,
                (unsigned long long)n_routed, (unsigned long long)n_ctx, (unsigned long long)n_hit,
                (unsigned long long)n_disagree, (unsigned long long)n_over, (unsigned long long)n_over_right,
                (unsigned long long)(n_over - n_over_right), S2_THRESH);
    std::printf("STAGE2 warmup %llu, measured instructions %llu, overrides %s\n", (unsigned long long)warmup,
                (unsigned long long)measured_instr, no_override ? "DISABLED" : "on");
    if (FILE* f = summary ? std::fopen(summary, "w") : nullptr) {
      std::fprintf(f, "{\"cond\": %llu, \"tage_miss\": %llu, \"final_miss\": %llu, \"instr\": %llu, \"warmup\": %llu, "
                      "\"routed\": %llu, \"ctx\": %llu, \"dir_hit\": %llu, \"disagree\": %llu, \"over\": %llu, "
                      "\"over_right\": %llu, \"no_override\": %d, \"threshold\": %d, \"storage_bits\": %llu}\n",
                   (unsigned long long)n_cond, (unsigned long long)n_tage_miss, (unsigned long long)n_final_miss,
                   (unsigned long long)measured_instr, (unsigned long long)warmup, (unsigned long long)n_routed,
                   (unsigned long long)n_ctx, (unsigned long long)n_hit, (unsigned long long)n_disagree,
                   (unsigned long long)n_over, (unsigned long long)n_over_right, no_override ? 1 : 0, S2_THRESH,
                   (unsigned long long)TOTAL_BITS);
      std::fclose(f);
    }
  }
};

}  // namespace s2
static s2::Stage2 stage2;
