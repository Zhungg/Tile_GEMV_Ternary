#!/usr/bin/env bash
# Lint all RTL with Verilator. Each module in rtl/files.f (package excluded) is linted as top.
set -euo pipefail
cd "$(dirname "$0")/.."

verilator --version
status=0
for top in $(grep -v '_pkg\.sv$' rtl/files.f | xargs -n1 basename | sed 's/\.sv$//'); do
  echo "== lint $top"
  verilator --lint-only -Wall -sv --top-module "$top" -f rtl/files.f || status=1
done
exit $status
