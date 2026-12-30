#!/usr/bin/env bash
# End-to-end external EDA, foundry GDSII, and FDM slicer verification gate for `steric`.
# Checks steric-eda outputs against three independent external tools when installed:
#   1. Yosys RTL synthesis -> steric-eda (combinational, sequential, sync-reset, Bennett reversible)
#   2. PrusaSlicer CLI -> watertight manifold, bed-fit, and zero floating/bridge warnings on --split-plates
#   3. KLayout (`klayout.db`) & `gdstk` -> GDSII v6.0 binary compliance + width/space DRC on
#      both Multi-Poly Surface and MEMSCAP PolyMUMPs Rev 14 foundry stacks.
#
# Usage: ./scripts/verify_external_eda.sh [PYTHON_BIN_WITH_KLAYOUT]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY_KLAYOUT="${1:-python3}"
OUT_DIR="${TMPDIR:-/tmp}/steric_external_eda_verify"
rm -rf "${OUT_DIR}"
mkdir -p "${OUT_DIR}/plates_fredkin" "${OUT_DIR}/plates_cuccaro1" "${OUT_DIR}/gds"

echo "==> Building steric-eda (release)"
cargo build --manifest-path "${ROOT}/Cargo.toml" --release -p steric-eda --bin steric-eda
EDA="${ROOT}/target/release/steric-eda"

# 1. Yosys RTL verification
if command -v yosys >/dev/null 2>&1; then
  echo "==> [1/3] Yosys $(yosys -V | head -n 1)"
  for v in full_adder counter_2bit alu_cpu_4bit; do
    yosys -q -p "
      read_verilog ${ROOT}/examples/verilog/${v}.v;
      synth -flatten -auto-top;
      dfflegalize -cell \$_DFF_P_ 01;
      abc -g NOR,AND,OR,XOR,NAND,XNOR,ANDNOT;
      opt_clean -purge;
      write_json ${OUT_DIR}/yosys_${v}.json
    "
    "${EDA}" --yosys "${OUT_DIR}/yosys_${v}.json" --circuit "${OUT_DIR}/circuit_${v}.json"
  done
  "${EDA}" --yosys "${OUT_DIR}/yosys_full_adder.json" --bennett --circuit "${OUT_DIR}/circuit_fa_bennett.json"
else
  echo "==> [1/3] SKIP Yosys (not found in PATH)"
fi

# 2. PrusaSlicer CLI STL verification
SLICER=""
if command -v prusa-slicer >/dev/null 2>&1; then
  SLICER="prusa-slicer"
elif [ -x "/Applications/PrusaSlicer.app/Contents/MacOS/PrusaSlicer" ]; then
  SLICER="/Applications/PrusaSlicer.app/Contents/MacOS/PrusaSlicer"
fi

"${EDA}" --builtin rev_fredkin --material polymer --split-plates "${OUT_DIR}/plates_fredkin"
"${EDA}" --builtin cuccaro1 --material polymer --split-plates "${OUT_DIR}/plates_cuccaro1"

if [ -n "${SLICER}" ]; then
  echo "==> [2/3] PrusaSlicer CLI DFM & G-code verification"
  for stl in "${OUT_DIR}"/plates_*/*.stl; do
    INFO="$("${SLICER}" --info "${stl}")"
    echo "${INFO}" | grep -q "manifold = yes" || { echo "FAIL: ${stl} non-manifold in PrusaSlicer"; exit 1; }
    LOG="$("${SLICER}" --export-gcode --layer-height=0.2 --nozzle-diameter=0.4 --perimeters=2 --fill-density=20% --bed-shape=0x0,220x0,220x220,0x220 --output "${stl%.stl}.gcode" "${stl}" 2>&1)"
    if echo "${LOG}" | grep -Eq "Floating object part|Floating bridge anchors|Loose extrusions|Long bridging extrusions"; then
      echo "FAIL: ${stl} triggered floating/bridging slicer warnings:"
      echo "${LOG}"
      exit 1
    fi
    echo "  PASS $(basename "$(dirname "${stl}")")/$(basename "${stl}") (manifold=yes, 0 floating/bridge warnings)"
  done
else
  echo "==> [2/3] SKIP PrusaSlicer (not installed)"
fi

# 3. KLayout (`klayout.db`) & `gdstk` Foundry GDSII DRC verification
"${EDA}" --builtin full-adder --pdk pdk2 --pdk2-stack multipoly \
  --export-gds "${OUT_DIR}/gds/fa_multipoly.gds" \
  --export-lyp "${OUT_DIR}/gds/fa_multipoly.lyp" \
  --export-drc "${OUT_DIR}/gds/fa_multipoly.drc"
"${EDA}" --builtin full-adder --pdk pdk2 --pdk2-stack polymumps \
  --export-gds "${OUT_DIR}/gds/fa_polymumps.gds" \
  --export-svg "${OUT_DIR}/gds/fa_polymumps.svg" \
  --export-lyp "${OUT_DIR}/gds/fa_polymumps.lyp" \
  --export-drc "${OUT_DIR}/gds/fa_polymumps.drc"

if "${PY_KLAYOUT}" -c "import klayout.db" >/dev/null 2>&1; then
  echo "==> [3/3] KLayout C++ engine GDSII & DRC verification"
  "${PY_KLAYOUT}" - "${OUT_DIR}/gds/fa_multipoly.gds" "${OUT_DIR}/gds/fa_polymumps.gds" << 'EOF'
import sys
import klayout.db as db

try:
    import gdstk
except ImportError:
    gdstk = None

checks = [
    ("MultiPolySurface", sys.argv[1], {
        1: (250, 350), 2: (250, 350), 3: (250, 350), 4: (250, 350),
        5: (250, 350), 6: (250, 350), 7: (250, 350),
    }),
    ("MEMSCAP PolyMUMPs", sys.argv[2], {
        13: (2000, 2000), 43: (4000, 4000), 45: (2000, 2000),
        48: (4000, 4000), 49: (2000, 2000), 50: (2000, 2000), 51: (3000, 3000),
    }),
]

for label, path, rules in checks:
    if gdstk is not None:
        lib = gdstk.read_gds(path)
        assert abs(lib.precision - 1e-9) < 1e-15, f"{label}: unexpected precision {lib.precision}"
    layout = db.Layout()
    layout.read(path)
    assert abs(layout.dbu - 0.001) < 1e-9, f"{label}: unexpected dbu {layout.dbu}"
    top = layout.top_cell()
    w_tot = s_tot = 0
    for li in sorted(layout.layer_indexes(), key=lambda i: layout.get_info(i).layer):
        info = layout.get_info(li)
        w_nm, s_nm = rules[info.layer]
        reg = db.Region(top.begin_shapes_rec(li)).merged()
        w_tot += reg.width_check(w_nm).count()
        s_tot += reg.space_check(s_nm).count()
    assert w_tot == 0 and s_tot == 0, f"{label}: KLayout DRC failed (width={w_tot}, space={s_tot})"
    print(f"  PASS {label}: {len(layout.layer_indexes())} layers, width_viol=0, space_viol=0 (dbu=1 nm)")
EOF
else
  echo "==> [3/3] SKIP KLayout Python check (pass a venv python with 'klayout' installed)"
fi

echo "==> External EDA verification COMPLETE"
