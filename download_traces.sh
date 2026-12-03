#!/bin/bash
# Fetches the SPECint SimPoint set into the real traces folder.
# Resumable: completed files are skipped, partial ones restart cleanly.
cd ~/ChampSim/traces || exit 1
BASE=https://dpc3.compas.cs.stonybrook.edu/champsim-traces/speccpu
for t in \
  600.perlbench_s-570B 600.perlbench_s-1273B \
  602.gcc_s-1850B 602.gcc_s-2375B \
  605.mcf_s-994B 605.mcf_s-1554B \
  620.omnetpp_s-141B 620.omnetpp_s-874B \
  623.xalancbmk_s-10B 623.xalancbmk_s-202B 623.xalancbmk_s-592B \
  625.x264_s-12B 625.x264_s-20B 625.x264_s-39B \
  631.deepsjeng_s-928B \
  641.leela_s-149B 641.leela_s-602B 641.leela_s-1083B \
  648.exchange2_s-72B 648.exchange2_s-584B 648.exchange2_s-1712B \
  657.xz_s-56B 657.xz_s-2302B 657.xz_s-4994B
do
  f="$t.champsimtrace.xz"
  [ -f "$f" ] && { echo "have $f"; continue; }
  echo "downloading $f  $(date +%H:%M:%S)"
  curl -fsS -C - -o "$f.part" "$BASE/$f" && mv "$f.part" "$f" || echo "FAILED $f"
done
echo "downloads finished: $(ls *.champsimtrace.xz | wc -l) traces"
