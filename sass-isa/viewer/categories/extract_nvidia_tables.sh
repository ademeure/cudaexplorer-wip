#!/bin/bash
# Pull opcode -> category rows out of a saved copy of NVIDIA's CUDA Binary Utilities page, one table at a time.
# Usage: extract_nvidia_tables.sh <page.html>   Output (stdout): family<TAB>category<TAB>opcode
set -euo pipefail
page="$1"
for spec in "turing-turing-instruction-set-table turing" \
            "ampere-ampere-instruction-set-table ampere_ada" \
            "hopper-hopper-instruction-set-table hopper" \
            "id13 blackwell_rubin"; do
  id="${spec% *}"; family="${spec#* }"
  # awk reads the page itself and stops at the first match, so no pipe can end early under pipefail
  start=$(awk -v pat="<table [^>]*id=\"$id\"" '$0 ~ pat { print NR; exit }' "$page")
  end=$(awk -v s="$start" 'NR >= s && /<\/table>/ { print NR - s + 1; exit }' "$page")
  category=""
  # The first cell of each body row is the line after its <tr ...>.
  sed -n "${start},$((start + end - 1))p" "$page" | grep -A1 '^<tr' | grep '^<td' | while IFS= read -r cell; do
    if [[ "$cell" =~ \<strong\>([^\<]*)\</strong\> ]]; then
      category="${BASH_REMATCH[1]}"
    elif [[ "$cell" =~ ^\<td[^\>]*\>\<p\>([^\<]*)\</p\>\</td\>$ ]]; then
      printf '%s\t%s\t%s\n' "$family" "$category" "${BASH_REMATCH[1]}"
    else
      printf 'UNPARSED\t%s\t%s\n' "$family" "$cell" >&2
    fi
  done
done
