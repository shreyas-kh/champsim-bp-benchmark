// probe_gate.h (v2): stage-1 gate + value-prediction logger for the CBP2025 framework.
// Included by cond_branch_predictor_interface.cc. Does NOT change any prediction.
//
// New in v2: a realistic value predictor runs over EVERY instruction that writes a register.
//   * it predicts at FETCH, from state built only from instructions that already COMMITTED
//     (no peeking), and is trained at commit
//   * four predictors per static instruction: last value, stride, 2-delta stride, and an
//     order-2 context predictor (FCM: the value that followed the same two previous values)
//   * each has a 3-bit confidence counter (incremented when right, reset when wrong)
// For every routed conditional branch the log records the two values its condition depends on
// ("leaves": the compare's operands for a flags branch, otherwise the branch's own source
// registers), their true values, whether they were ready at prediction time, and what each
// value predictor had guessed for them, with confidence.
//
// Environment variables (unchanged from v1):
//   CBP_PROBE_LOG=<path>, CBP_PROBE_LOG_ALL=1, CBP_PROBE_SUMMARY=<path>, CBP_PROBE_WARMUP=<instr>
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>
#include <algorithm>
#include "lib/sim_common_structs.h"

namespace probe {

constexpr int GATE_N = 32;
constexpr uint64_t GATE_AGE = 65536;
constexpr int GATE_ACTIVE = 2;
constexpr uint8_t CLS_NONE = 255;
constexpr int RFFLAGS_REG = 64;
constexpr int NPRED = 4;                 // last, stride, 2-delta, context
constexpr int FCM_BITS = 18;             // 256K-entry shared context table

static inline uint64_t uid(uint64_t seq, uint8_t piece) { return (seq << 4) | (piece & 0xF); }
// value-predictor key: the pieces of one instruction write different values, so they get separate entries
static inline uint64_t vpkey(uint64_t pc, uint8_t piece) { return pc ^ ((uint64_t)piece << 56); }
static inline uint64_t mix(uint64_t x) { x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33; return x; }

// ---------------------------------------------------------------- stage-1 gate (unchanged)
struct Gate {
  struct E { uint64_t pc = 0; uint8_t ctr = 0; uint8_t hist = 0; bool valid = false; };
  E t[GATE_N];
  std::unordered_map<uint64_t, uint8_t> cand;
  uint64_t resolved = 0;
  E* find(uint64_t pc) { for (auto& e : t) if (e.valid && e.pc == pc) return &e; return nullptr; }
  bool active(uint64_t pc) { E* e = find(pc); return e && e->ctr >= GATE_ACTIVE; }
  bool missed_recently(uint64_t pc) { E* e = find(pc); return e && e->hist != 0; }
  void age() {
    for (auto& e : t) if (e.valid) e.ctr >>= 1;
    for (auto it = cand.begin(); it != cand.end();) { it->second >>= 1; if (!it->second) it = cand.erase(it); else ++it; }
  }
  void resolve(uint64_t pc, bool miss) {
    if (++resolved % GATE_AGE == 0) age();
    E* e = find(pc);
    if (e) { e->hist = (uint8_t)((e->hist << 1) | (miss ? 1 : 0)); if (miss && e->ctr < 255) e->ctr++; return; }
    if (!miss) return;
    for (auto& x : t) if (!x.valid) { x = E{pc, 1, 1, true}; return; }
    unsigned c = std::min<unsigned>(255, (unsigned)cand[pc] + 1);
    E* v = &t[0];
    for (auto& x : t) if (x.ctr < v->ctr) v = &x;
    if (c > v->ctr) { if (v->ctr) cand[v->pc] = v->ctr; *v = E{pc, (uint8_t)c, 1, true}; cand.erase(pc); }
    else cand[pc] = (uint8_t)c;
    if (cand.size() > 4 * GATE_N) {
      auto m = std::min_element(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.second < b.second; });
      cand.erase(m);
    }
  }
};

// ---------------------------------------------------------------- value predictor (per static instruction)
struct VPEntry {
  uint64_t last = 0, prev = 0, stride = 0, s2 = 0, s2_cand = 0;
  uint32_t seen = 0;
  uint8_t conf[NPRED] = {0, 0, 0, 0};
};
struct VPPred { uint64_t v[NPRED]; uint8_t conf[NPRED]; uint8_t valid; uint8_t inflight; };

struct ValuePredictor {
  std::unordered_map<uint64_t, VPEntry> tab;
  std::vector<uint64_t> fcm = std::vector<uint64_t>(1u << FCM_BITS, 0);
  static uint32_t fidx(uint64_t pc, uint64_t a, uint64_t b) { return (uint32_t)(mix(pc ^ mix(a) * 3 ^ mix(b) * 7) & ((1u << FCM_BITS) - 1)); }
  // prediction for the instance of pc being fetched now, from committed state only.
  // `ahead` = older instances of the same instruction still in flight (fetched, not committed):
  // stride predictors extrapolate over them and the context predictor chains through them.
  bool predict(uint64_t pc, uint32_t ahead, VPPred& p) {
    auto it = tab.find(pc);
    if (it == tab.end() || it->second.seen == 0) { p.valid = 0; return false; }
    const VPEntry& e = it->second;
    const uint64_t steps = (uint64_t)ahead + 1;
    p.v[0] = e.last;
    p.v[1] = e.last + e.stride * steps;
    p.v[2] = e.last + e.s2 * steps;
    if (e.seen >= 2) {
      uint64_t a = e.prev, b = e.last;
      for (uint32_t i = 0; i < std::min<uint32_t>(ahead + 1, 8); i++) { uint64_t c = fcm[fidx(pc, a, b)]; a = b; b = c; }
      p.v[3] = b;
    } else {
      p.v[3] = e.last;
    }
    p.inflight = (uint8_t)std::min<uint32_t>(ahead, 255);
    for (int i = 0; i < NPRED; i++) p.conf[i] = e.conf[i];
    p.valid = 1;
    return true;
  }
  // train at commit with the true value; `made` is what was predicted at this instance's fetch
  void train(uint64_t pc, uint64_t value, const VPPred* made) {
    VPEntry& e = tab[pc];
    if (made && made->valid)
      for (int i = 0; i < NPRED; i++) e.conf[i] = (made->v[i] == value) ? (uint8_t)std::min(7, e.conf[i] + 1) : 0;
    if (e.seen >= 2) fcm[fidx(pc, e.prev, e.last)] = value;
    if (e.seen >= 1) {
      uint64_t s = value - e.last;
      if (s == e.s2_cand) e.s2 = s;           // 2-delta: adopt a stride only after seeing it twice in a row
      e.s2_cand = s;
      e.stride = s;
    }
    e.prev = e.last; e.last = value;
    if (e.seen < 0xFFFFFFFFu) e.seen++;
  }
};

// ---------------------------------------------------------------- committed register file with producer info
struct Prod {
  uint64_t value = 0, pc = 0, seq = 0, exec = 0;
  uint8_t cls = CLS_NONE;
  VPPred vp{};      // value predictions made for this instance at its fetch
};
struct RFEntry {
  Prod p;
  Prod src[2];
  uint16_t src_reg[2] = {0xFFFF, 0xFFFF};
};

#pragma pack(push, 1)
struct LeafRec {     // 64 bytes
  uint16_t reg; uint8_t cls; uint8_t ready; uint32_t dist;
  uint64_t value; uint64_t pc;
  uint64_t pred[NPRED]; uint8_t conf[NPRED];
  uint8_t has_pred; uint8_t inflight; uint8_t pad[2];
};
struct BrRec2 {      // 24 + 2*64 = 152 bytes
  uint64_t seq; uint64_t pc;
  uint8_t taken, pred, routed, active, conf, hitbank, scflip, flags_branch;
  LeafRec leaf[2];
};
#pragma pack(pop)
static_assert(sizeof(LeafRec) == 64, "LeafRec must be 64 bytes");
static_assert(sizeof(BrRec2) == 152, "BrRec2 must be 152 bytes");

struct PredInfo { uint64_t cycle; uint8_t pred, routed, active, conf, hitbank, scflip; };

struct Probe {
  Gate gate;
  ValuePredictor vp;
  std::vector<RFEntry> rf = std::vector<RFEntry>(256);
  std::unordered_map<uint64_t, uint64_t> exec_cycle;
  std::unordered_map<uint64_t, PredInfo> pred;
  std::unordered_map<uint64_t, VPPred> vpred;   // uid -> value predictions made at fetch (until commit)
  std::unordered_map<uint64_t, uint32_t> inflight; // pc -> instances fetched but not yet committed
  FILE* log = nullptr; bool log_all = false; const char* summary = nullptr; uint64_t warmup = 0;
  uint64_t committed = 0, n_cond = 0, n_miss = 0, n_routed = 0, n_routed_miss = 0, n_active = 0, n_active_miss = 0, n_logged = 0;
  uint64_t vp_made = 0, vp_right[NPRED] = {0, 0, 0, 0};
  // drift and accuracy diagnostics, only with CBP_PROBE_DIAG=<path>
  FILE* diag = nullptr;
  std::unordered_map<uint64_t, std::pair<uint64_t, uint64_t>> fc;   // (pc, piece) -> (fetches, commits)
  uint64_t d_fetch = 0, d_commit = 0, d_underflow = 0, iv_n = 0, iv_sum = 0, iv_max = 0;
  static constexpr int NB = 7;                                         // in-flight buckets 0,1,2-3,4-7,8-15,16-63,64+
  static int bucket(uint32_t a) { return a == 0 ? 0 : a == 1 ? 1 : a < 4 ? 2 : a < 8 ? 3 : a < 16 ? 4 : a < 64 ? 5 : 6; }
  uint64_t b_made[NB] = {}, b_right[NB][NPRED] = {}, c_made[12] = {}, c_right[12][NPRED] = {};

  void begin() {
    if (const char* p = std::getenv("CBP_PROBE_LOG")) { log = std::fopen(p, "wb"); if (log) std::fwrite("CBPPRB02", 1, 8, log); }
    log_all = std::getenv("CBP_PROBE_LOG_ALL") != nullptr;
    summary = std::getenv("CBP_PROBE_SUMMARY");
    if (const char* w = std::getenv("CBP_PROBE_WARMUP")) warmup = std::strtoull(w, nullptr, 10);
    if (const char* d = std::getenv("CBP_PROBE_DIAG")) diag = std::fopen(d, "w");
  }

  void on_fetch(uint64_t seq, uint8_t piece, uint64_t pc) {
    const uint64_t vk = vpkey(pc, piece);
    uint32_t& k = inflight[vk];
    if (diag) { fc[vk].first++; d_fetch++; iv_n++; iv_sum += k; iv_max = std::max<uint64_t>(iv_max, k); }
    VPPred p{};
    if (vp.predict(vk, k, p)) vpred[uid(seq, piece)] = p;
    k++;
  }

  template <class TAGE>
  void on_predict(uint64_t seq, uint8_t piece, uint64_t pc, uint64_t cycle, bool final_pred, const TAGE& t, bool medconf) {
    const bool act = gate.active(pc);
    const bool high = t.HighConf;
    const bool routed = act && (!high || gate.missed_recently(pc));
    uint8_t conf = high ? 0 : (medconf ? 1 : (t.LowConf ? 2 : 3));
    pred[uid(seq, piece)] = PredInfo{cycle, (uint8_t)final_pred, (uint8_t)routed, (uint8_t)act, conf,
                                     (uint8_t)t.HitBank, (uint8_t)(final_pred != t.pred_inter)};
  }

  void on_execute(uint64_t seq, uint8_t piece, uint64_t pc, bool pred_dir, const ExecuteInfo& ei, uint64_t cycle) {
    exec_cycle[uid(seq, piece)] = cycle;
    if (is_cond_br(ei.dec_info.insn_class)) gate.resolve(pc, pred_dir != ei.taken.value());
  }

  LeafRec make(uint16_t reg, const Prod& p, uint64_t br_seq, uint64_t br_cycle) {
    LeafRec s{};
    s.reg = reg; s.cls = p.cls; s.value = p.value; s.pc = p.pc;
    s.ready = (p.cls != CLS_NONE && p.exec <= br_cycle) ? 1 : 0;
    s.dist = (p.cls != CLS_NONE && br_seq > p.seq) ? (uint32_t)std::min<uint64_t>(br_seq - p.seq, 0xFFFFFFFFu) : 0xFFFFFFFFu;
    s.has_pred = p.vp.valid; s.inflight = p.vp.inflight;
    for (int i = 0; i < NPRED; i++) { s.pred[i] = p.vp.valid ? p.vp.v[i] : 0; s.conf[i] = p.vp.valid ? p.vp.conf[i] : 0; }
    return s;
  }

  void on_commit(uint64_t seq, uint8_t piece, uint64_t pc, const ExecuteInfo& ei) {
    const uint64_t u = uid(seq, piece);
    uint64_t ex = 0;
    if (auto it = exec_cycle.find(u); it != exec_cycle.end()) { ex = it->second; exec_cycle.erase(it); }
    VPPred made{}; made.valid = 0;
    if (auto it = vpred.find(u); it != vpred.end()) { made = it->second; vpred.erase(it); }
    const uint64_t vk = vpkey(pc, piece);
    if (diag) { fc[vk].second++; d_commit++; }
    if (auto it = inflight.find(vk); it != inflight.end() && it->second > 0) it->second--;
    else if (diag) d_underflow++;                // a commit with no matching fetch would show up here
    const auto& srcs = ei.dec_info.src_reg_info;
    const bool measuring = committed >= warmup;
    if (is_cond_br(ei.dec_info.insn_class)) {
      auto it = pred.find(u);
      if (it != pred.end()) {
        const PredInfo pi = it->second; pred.erase(it);
        const bool taken = ei.taken.value(), miss = pi.pred != taken;
        if (measuring) {
          n_cond++; n_miss += miss;
          if (pi.active) { n_active++; n_active_miss += miss; }
          if (pi.routed) { n_routed++; n_routed_miss += miss; }
        }
        if (log && measuring && (pi.routed || log_all)) {
          BrRec2 r{};
          r.seq = seq; r.pc = pc; r.taken = taken; r.pred = pi.pred; r.routed = pi.routed; r.active = pi.active;
          r.conf = pi.conf; r.hitbank = pi.hitbank; r.scflip = pi.scflip;
          const bool fl = !srcs.empty() && srcs[0] == RFFLAGS_REG;
          r.flags_branch = fl;
          if (fl) {   // leaves = the two operands of the instruction that set the flags
            const RFEntry& e = rf[RFFLAGS_REG];
            for (int j = 0; j < 2; j++) r.leaf[j] = make(e.src_reg[j], e.src[j], seq, pi.cycle);
          } else {    // leaves = the branch's own source registers
            for (int j = 0; j < 2; j++)
              r.leaf[j] = j < (int)srcs.size() ? make((uint16_t)srcs[j], rf[srcs[j] & 0xFF].p, seq, pi.cycle) : make(0xFFFF, Prod{}, seq, pi.cycle);
          }
          std::fwrite(&r, sizeof r, 1, log); n_logged++;
        }
      }
    }
    if (ei.dec_info.dst_reg_info.has_value()) {
      const uint64_t value = ei.dst_reg_value.value_or(0);
      const int dst = (int)(ei.dec_info.dst_reg_info.value() & 0xFF);
      RFEntry ne;
      for (int j = 0; j < 2 && j < (int)srcs.size(); j++) { ne.src[j] = rf[srcs[j] & 0xFF].p; ne.src_reg[j] = (uint16_t)srcs[j]; }
      ne.p.value = value; ne.p.pc = pc; ne.p.seq = seq; ne.p.exec = ex; ne.p.cls = (uint8_t)ei.dec_info.insn_class; ne.p.vp = made;
      rf[dst] = ne;
      if (dst != RFFLAGS_REG) {                 // value-predict real data, not the flags register
        if (measuring && made.valid) { vp_made++; for (int i = 0; i < NPRED; i++) vp_right[i] += (made.v[i] == value); }
        if (diag && measuring && made.valid) {
          const int b = bucket(made.inflight), c = std::min<int>((int)ei.dec_info.insn_class, 11);
          b_made[b]++; c_made[c]++;
          for (int i = 0; i < NPRED; i++) { b_right[b][i] += (made.v[i] == value); c_right[c][i] += (made.v[i] == value); }
        }
        vp.train(vk, value, made.valid ? &made : nullptr);
      }
    }
    if (ei.dec_info.insn_class != InstClass::undefInstClass) {
      committed += (piece == 0);
      if (diag && piece == 0 && committed % 10000000 == 0) diag_interval();
    }
  }

  void diag_interval() {
    uint64_t tot = 0, mx = 0, nz = 0;
    for (auto& kv : inflight) if (kv.second) { tot += kv.second; nz++; mx = std::max<uint64_t>(mx, kv.second); }
    std::fprintf(diag, "interval committed=%llu  at_fetch: mean=%.3f max=%llu  snapshot: total=%llu keys=%llu max=%llu mean_nonzero=%.3f  underflow=%llu\n",
                 (unsigned long long)committed, iv_n ? (double)iv_sum / iv_n : 0.0, (unsigned long long)iv_max,
                 (unsigned long long)tot, (unsigned long long)nz, (unsigned long long)mx, nz ? (double)tot / nz : 0.0,
                 (unsigned long long)d_underflow);
    iv_n = iv_sum = iv_max = 0;
  }

  void diag_end() {
    uint64_t mism = 0, more_commits = 0, sumd = 0, maxd = 0, tot = 0;
    for (auto& kv : fc) if (kv.second.first != kv.second.second) {
      const uint64_t a = kv.second.first, b = kv.second.second, d = a > b ? a - b : b - a;
      mism++; more_commits += b > a; sumd += d; maxd = std::max(maxd, d);
    }
    for (auto& kv : inflight) tot += kv.second;
    std::fprintf(diag, "end fetch=%llu commit=%llu keys=%zu keys_fetch_ne_commit=%llu keys_commit_gt_fetch=%llu sum_abs_diff=%llu max_abs_diff=%llu underflow=%llu inflight_total=%llu\n",
                 (unsigned long long)d_fetch, (unsigned long long)d_commit, fc.size(), (unsigned long long)mism,
                 (unsigned long long)more_commits, (unsigned long long)sumd, (unsigned long long)maxd,
                 (unsigned long long)d_underflow, (unsigned long long)tot);
    static const char* bn[NB] = {"0", "1", "2-3", "4-7", "8-15", "16-63", "64+"};
    for (int b = 0; b < NB; b++)
      std::fprintf(diag, "inflight %-5s made=%llu right: last=%llu stride=%llu 2delta=%llu context=%llu\n", bn[b], (unsigned long long)b_made[b],
                   (unsigned long long)b_right[b][0], (unsigned long long)b_right[b][1], (unsigned long long)b_right[b][2], (unsigned long long)b_right[b][3]);
    for (int c = 0; c < 12; c++) if (c_made[c])
      std::fprintf(diag, "class %-14s made=%llu right: last=%llu stride=%llu 2delta=%llu context=%llu\n", cInfo[c], (unsigned long long)c_made[c],
                   (unsigned long long)c_right[c][0], (unsigned long long)c_right[c][1], (unsigned long long)c_right[c][2], (unsigned long long)c_right[c][3]);
    std::fclose(diag);
  }

  void end() {
    if (log) std::fclose(log);
    if (diag) diag_end();
    FILE* f = summary ? std::fopen(summary, "w") : stderr;
    std::fprintf(f, "{\"version\": 2, \"cond\": %llu, \"miss\": %llu, \"active\": %llu, \"active_miss\": %llu, \"routed\": %llu, "
                    "\"routed_miss\": %llu, \"logged\": %llu, \"vp_made\": %llu, \"vp_right\": [%llu, %llu, %llu, %llu]}\n",
                 (unsigned long long)n_cond, (unsigned long long)n_miss, (unsigned long long)n_active, (unsigned long long)n_active_miss,
                 (unsigned long long)n_routed, (unsigned long long)n_routed_miss, (unsigned long long)n_logged, (unsigned long long)vp_made,
                 (unsigned long long)vp_right[0], (unsigned long long)vp_right[1], (unsigned long long)vp_right[2], (unsigned long long)vp_right[3]);
    if (summary) std::fclose(f);
  }
};

}  // namespace probe
static probe::Probe cbp_probe;
