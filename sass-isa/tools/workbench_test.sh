#!/usr/bin/env bash
# One command to verify the whole SASS workbench.
# GPU-free checks always run (unit self-tests + the /api/value_diff endpoint).
# GPU checks (round-trip + FP64 demo) run when a GPU + cuda-edit are present and
# self-skip otherwise. Exits 1 if a check that ran FAILED, else 97 (NOT MEASURED)
# if one skipped, unless --allow-skip.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PASS=0; FAIL=0; SKIP=0
run(){ # <label> <cmd...>: exit 97, or exit 0 with a ^SKIP line, is a skip
  local label="$1" rc; shift
  out=$("$@" 2>&1); rc=$?
  if [ "$rc" -eq 97 ] || { [ "$rc" -eq 0 ] && grep -qi '^SKIP' <<<"$out"; }; then
    echo "SKIP  $label"; SKIP=$((SKIP+1))
  elif [ "$rc" -eq 0 ]; then echo "PASS  $label"; PASS=$((PASS+1))
  else
    echo "FAIL  $label"; FAIL=$((FAIL+1)); echo "$out" | tail -4 | sed 's/^/        /'
  fi
}

echo "== GPU-free unit self-tests =="
run "value_divergence --selftest"  python3 "$HERE/value_divergence.py" --selftest
run "trace_divergence --selftest"  python3 "$HERE/trace_divergence.py" --selftest

echo "== /api/value_diff endpoint smoke (GPU-free) =="
run "serve /api/value_diff" bash -c '
  cd "'"$HERE"'/../viewer"
  python3 - <<"PY"
import base64,json,struct
b=base64.b64encode(struct.pack("<4d",1,2,3,4)).decode()
e=base64.b64encode(struct.pack("<4d",1,2,3,5)).decode()
json.dump({"baseline_b64":b,"edited_b64":e,"dtype":"f64"},open("/tmp/wbt_div.json","w"))
PY
  VIEWER_PORT=8811 VIEWER_HOST=127.0.0.1 python3 serve.py >/tmp/wbt_srv.log 2>&1 &
  SRV=$!; trap "kill $SRV 2>/dev/null" EXIT
  r=$(curl --retry 15 --retry-connrefused --retry-delay 1 -s -X POST --data-binary @/tmp/wbt_div.json http://127.0.0.1:8811/api/value_diff)
  echo "$r" | python3 -c "import sys,json; d=json.load(sys.stdin); assert d[\"ok\"] and d[\"verdict\"]==\"diverged\" and d[\"diverged\"]==1, d; print(\"ok\")"
'

echo "== GPU end-to-end (self-skip without GPU/cuda-edit) =="
run "roundtrip_selftest" "$HERE/roundtrip_selftest.sh"
run "fp64_demo"          "$HERE/fp64_demo.sh"

echo "------------------------------------------"
echo "workbench: $PASS passed, $FAIL failed, $SKIP skipped"
[ "$FAIL" -eq 0 ] || exit 1
[ "$SKIP" -eq 0 ] || [ "${1:-}" = --allow-skip ] || exit 97
