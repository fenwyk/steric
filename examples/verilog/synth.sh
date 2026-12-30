#!/usr/bin/env bash
# End-to-end Verilog -> Yosys JSON -> steric-eda (PDK-0 or PDK-1) -> steric-app & printable STL plates.
# Usage: ./examples/verilog/synth.sh [full_adder|counter_2bit|alu_cpu_4bit] [pdk0|pdk1] [diamond|polymer]
set -euo pipefail

DESIGN="${1:-counter_2bit}"
PDK="${2:-pdk1}"
MATERIAL="${3:-polymer}"
OUT_DIR="target/synth_${DESIGN}_${PDK}"
mkdir -p "${OUT_DIR}"

if ! command -v yosys >/dev/null 2>&1; then
  echo "yosys not found in PATH. Install with 'brew install yosys' or run steric-eda --builtin directly:"
  echo "  cargo run --release -p steric-eda --bin steric-eda -- --builtin counter2 --pdk ${PDK} --material ${MATERIAL} --circuit ${OUT_DIR}/circuit.json --split-plates ${OUT_DIR}/plates"
  exit 1
fi

yosys -q -p "
  read_verilog examples/verilog/${DESIGN}.v;
  synth -flatten -auto-top;
  dfflegalize -cell \$_DFF_P_ 01;
  abc -g NOR,AND,OR,XOR,NAND,XNOR,ANDNOT;
  opt_clean -purge;
  write_json ${OUT_DIR}/yosys.json
"

cargo run --release -p steric-eda --bin steric-eda -- \
  --yosys "${OUT_DIR}/yosys.json" \
  --pdk "${PDK}" \
  --material "${MATERIAL}" \
  --circuit "${OUT_DIR}/circuit.json" \
  --stl "${OUT_DIR}/assembly.stl" \
  --split-plates "${OUT_DIR}/plates"

echo "Ready! Open in 3D workbench with:"
echo "  cargo run --release -p steric-app -- --load ${OUT_DIR}/circuit.json"
