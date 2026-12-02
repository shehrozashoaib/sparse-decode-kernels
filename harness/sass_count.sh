#!/usr/bin/env bash
# Per-kernel SASS instruction histogram (no ncu needed): opcode counts of every kernel in <binary> whose
# (demangled) name contains <substring>. Static counts per kernel body, not dynamic; loops are counted once.
#     harness/sass_count.sh harness/bench tiledcsl_spmm
#     harness/sass_count.sh harness/bench 'bitmap_spmm<1>' -m    # -m keeps modifiers (LDG.E.128 vs LDG)
# Needs cuobjdump (CUDA toolkit) and c++filt. Does not touch the GPU: no gpu_run.sh needed.
set -euo pipefail
bin=${1:?usage: sass_count.sh <binary> <kernel-name-substring> [-m]}
pat=${2:?usage: sass_count.sh <binary> <kernel-name-substring> [-m]}
mods=${3:-}
cuobjdump -sass "$bin" | awk -v pat="$pat" -v mods="$mods" '
function flush() {
    if (fn != "" && index(fn, pat)) {
        printf "\n== %s  (%d instructions)\n", fn, total
        for (op in cnt) printf "%8d  %s\n", cnt[op], op | "sort -rn"
        close("sort -rn")
    }
    delete cnt; total = 0; fn = ""
}
/^[[:space:]]*Function : / {
    flush()
    sub(/^[[:space:]]*Function : /, "")
    cmd = "echo \x27" $0 "\x27 | c++filt"; cmd | getline fn; close(cmd)
    next
}
fn != "" && /^[[:space:]]*\/\*[0-9a-f]+\*\// {        # instruction lines look like   /*0120*/   LDG.E ... ;
    line = $0; sub(/^[[:space:]]*\/\*[0-9a-f]+\*\/[[:space:]]*/, "", line)
    if (line ~ /^@/) { sub(/^@!?U?P[0-9T][[:space:]]+/, "", line) }   # strip predicate
    op = line; sub(/[[:space:]].*/, "", op); sub(/;$/, "", op)
    if (mods != "-m") sub(/\..*/, "", op)
    if (op != "") { cnt[op]++; total++ }
}
END { flush() }'
