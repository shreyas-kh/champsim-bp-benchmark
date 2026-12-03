#!/usr/bin/env python3
"""
Stage C, part 2: do TAGE's hardest branches depend on loaded data?

Reads the ChampSim trace itself: xz-compressed 64-byte input_instr records
  ip, is_branch, branch_taken,
  2 destination registers, 4 source registers,
  2 destination memory addresses, 4 source memory addresses.
For every execution of each target branch it walks the register dataflow
backwards from the branch's flags input (the compare that sets it), up to
MAX_DEPTH producer hops inside the last WINDOW instructions, and records
whether that slice reaches a LOAD (an instruction with a source memory
address).

Reported per branch:
  load-dep   share of executions whose condition is computed from a load
  depth      median register hops from the branch back to that load
  dist       median instructions between that load and the branch
  top load   the load instruction that most often feeds it, and its share
  addrs      distinct addresses those loads read in the sample
  repeat     share of load-fed executions whose address was read before

Reading it: a branch fed by loads from ever-changing addresses is walking a
data structure; its outcome depends on the loaded VALUE, which ChampSim
traces do not record, so a history-only predictor cannot see it coming.
A branch with no load in its slice is computed from registers (a loop
counter, say). It is a heuristic: a load older than the window or deeper
than MAX_DEPTH hops is not found.

Usage:
  python3 load_dependence.py traces/605.mcf_s-994B.champsimtrace.xz \\
      results/stagec/605.mcf_s-994B.pcs [skip] [count]
skip / count: trace instructions to skip, then to analyse
(default 10M / 10M, i.e. the start of the simulated window).

Complexity: O(N * S) time for N instructions and slice size S (bounded by
MAX_DEPTH and 4 source registers per instruction); O(WINDOW) memory.
"""

import collections
import lzma
import statistics
import struct
import sys

REC = struct.Struct("<QBB2B4B2Q4Q")        # ChampSim input_instr, 64 bytes
assert REC.size == 64

# register ids from ChampSim's inc/instruction.h (verify before running)
REG_STACK_POINTER, REG_FLAGS, REG_INSTRUCTION_POINTER = 6, 25, 26

WINDOW = 256                                # instructions kept for the walk
MAX_DEPTH = 4                               # producer hops followed
CHUNK = REC.size * 65536                    # bytes per read


def main():
    trace, pcfile = sys.argv[1], sys.argv[2]
    skip = int(sys.argv[3]) if len(sys.argv) > 3 else 10_000_000
    count = int(sys.argv[4]) if len(sys.argv) > 4 else 10_000_000

    order = [int(line, 16) for line in open(pcfile) if line.strip()]
    targets = set(order)
    st = {pc: dict(n=0, taken=0, notbranch=0, dep=0, depth=[], dist=[],
                   load_pcs=collections.Counter(), addrs=collections.Counter())
          for pc in targets}

    ring = [None] * WINDOW                  # (index, ip, load addr, producers)
    last_writer = {}                        # register -> index of latest writer

    def slice_to_load(starts, cur):
        """Breadth-first walk back through producers: the first load found
        is the one with the fewest hops."""
        frontier = collections.deque((s, 1) for s in starts)
        seen = set()
        while frontier:
            i, d = frontier.popleft()
            if i in seen or cur - i >= WINDOW:
                continue
            seen.add(i)
            ent = ring[i % WINDOW]
            if ent is None or ent[0] != i:
                continue
            _, ip, addr, prods = ent
            if addr:
                return d, cur - i, ip, addr
            if d < MAX_DEPTH:
                frontier.extend((q, d + 1) for q in prods)
        return None

    f = lzma.open(trace, "rb")
    to_skip = skip * REC.size
    while to_skip > 0:
        b = f.read(min(CHUNK, to_skip))
        if not b:
            sys.exit("trace ended during skip")
        to_skip -= len(b)

    idx, done, leftover, report = 0, 0, b"", 2_000_000
    while done < count:
        buf = f.read(CHUNK)
        if not buf:
            break
        buf = leftover + buf
        usable = len(buf) - len(buf) % REC.size
        leftover = buf[usable:]

        for (ip, is_branch, taken, d0, d1, s0, s1, s2, s3,
             _m0, _m1, a0, a1, a2, a3) in REC.iter_unpack(buf[:usable]):
            srcs = [r for r in (s0, s1, s2, s3) if r and r != REG_INSTRUCTION_POINTER]
            prods = tuple(last_writer[r] for r in srcs if r in last_writer)
            addr = a0 or a1 or a2 or a3     # first source memory address

            if ip in targets:
                s = st[ip]
                s["n"] += 1
                s["taken"] += taken
                if not is_branch:
                    s["notbranch"] += 1
                # a conditional jump reads the flags; start from their writer
                if REG_FLAGS in srcs and REG_FLAGS in last_writer:
                    starts = [last_writer[REG_FLAGS]]
                else:
                    starts = list(prods)
                hit = slice_to_load(starts, idx)
                if hit:
                    depth, dist, lip, laddr = hit
                    s["dep"] += 1
                    s["depth"].append(depth)
                    s["dist"].append(dist)
                    s["load_pcs"][lip] += 1
                    s["addrs"][laddr] += 1

            ring[idx % WINDOW] = (idx, ip, addr, prods)
            for r in (d0, d1):
                if r:
                    last_writer[r] = idx
            idx += 1
            done += 1
            if done >= count:
                break

        if done >= report:
            print(f"  ... {done:,} instructions analysed", file=sys.stderr)
            report += 2_000_000

    print(f"\n{trace}: instructions {skip:,} to {skip + done:,}, "
          f"window {WINDOW}, depth {MAX_DEPTH}\n")
    print(f"{'PC':<10}{'execs':>9}{'taken':>7}{'load-dep':>10}{'depth':>7}{'dist':>7}"
          f"{'top load (share)':>22}{'addrs':>9}{'repeat':>8}  verdict")

    for pc in order:
        s = st[pc]
        if s["n"] == 0:
            print(f"{pc:<10x}  not executed in this window")
            continue
        n, dep_n = s["n"], s["dep"]
        dep = dep_n / n * 100
        depth = statistics.median(s["depth"]) if s["depth"] else float("nan")
        dist = statistics.median(s["dist"]) if s["dist"] else float("nan")
        if s["load_pcs"]:
            lpc, lc = s["load_pcs"].most_common(1)[0]
            top = f"{lpc:x} ({lc / dep_n * 100:.0f}%)"
        else:
            top = "-"
        total, distinct = sum(s["addrs"].values()), len(s["addrs"])
        repeat = (total - distinct) / total * 100 if total else 0.0

        if dep >= 80 and repeat < 50:
            verdict = "data-dependent: loads from changing addresses"
        elif dep >= 80:
            verdict = "load-fed, addresses mostly recur"
        elif dep >= 20:
            verdict = "partly load-fed"
        else:
            verdict = "register-computed (e.g. a loop counter)"

        print(f"{pc:<10x}{n:>9,}{s['taken'] / n * 100:>6.1f}%{dep:>9.1f}%{depth:>7.1f}{dist:>7.1f}"
              f"{top:>22}{distinct:>9,}{repeat:>7.1f}%  {verdict}")
        if s["notbranch"]:
            print(f"  WARNING: {s['notbranch']:,} executions not marked as branches "
                  f"-- check the trace record layout")


if __name__ == "__main__":
    main()
