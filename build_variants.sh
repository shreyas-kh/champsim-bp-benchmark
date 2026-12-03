#!/bin/bash
# Builds two frozen binaries from the patched tage_sc_l.cc:
#   demo/champsim_tage_probe  normal TAGE-SC-L (TAGE_SCALE 0) with the probe logger
#   demo/champsim_tage_big    same code, TAGE tables 16x larger (TAGE_SCALE 4)
# Leaves the source at TAGE_SCALE 0 and bin/champsim as the normal build.
# Run from ~/champsim_tage_new.
set -u
CFG=configs/tage_sc_l_alderlake.json
SRC=branch/tage_sc_l/tage_sc_l.cc

grep -q '#define TAGE_SCALE 0' "$SRC" || { echo "TAGE_SCALE 0 not found in $SRC: run patch_probe_v2.py first"; exit 1; }
restore() { sed -i '' 's/#define TAGE_SCALE 4/#define TAGE_SCALE 0/' "$SRC"; }
trap restore EXIT

build() {
  rm -rf .csconfig
  ./config.sh "$CFG" > /dev/null
  if ! make -j4 > build.log 2>&1; then
    grep -E "error" build.log | head -20
    echo "BUILD FAILED ($1): full output in build.log. Send me the lines above."
    exit 1
  fi
  echo "built $1"
}

mkdir -p demo
build normal && cp bin/champsim demo/champsim_tage_probe
sed -i '' 's/#define TAGE_SCALE 0/#define TAGE_SCALE 4/' "$SRC"
build big && cp bin/champsim demo/champsim_tage_big
restore
build "normal (restored)"
echo "done: demo/champsim_tage_probe and demo/champsim_tage_big. Next: ./validate_probe.sh"
