#!/usr/bin/env bash
# Interleaved R vs R2 runs of suite.R (and linalg_vs_r.R), then one table.
#
#   R2_BIN=G:/r2-target/release/r2.exe bash benchmarks/v042/run.sh [passes]
#
# Each pass runs R, R2 on one core (RAYON_NUM_THREADS=1) and R2 on every
# core back to back: R is serial, so the one-core column compares the code and
# the other column adds the machine. So all sides see the same machine
# state; the CPU clock is logged before and after every pass (this laptop
# throttles under sustained load). Raw output goes to benchmarks/v042/out/,
# the table to benchmarks/v042/out/table.md. Times are the range of the
# per-pass medians; each ratio is R's median over R2's (>1: R2 faster);
# "agree" compares the result digests (identical, or the relative gap).
set -u
cd "$(dirname "$0")"
R2_BIN="${R2_BIN:-../../target/release/r2.exe}"
RSCRIPT="${RSCRIPT:-C:/R/R-4.6.2/bin/x64/Rscript.exe}"
PASSES="${1:-3}"
mkdir -p out
rm -f out/*.txt
clock() { powershell -NoProfile -Command "(Get-CimInstance Win32_Processor).CurrentClockSpeed" 2>/dev/null | tr -d '\r'; }

for p in $(seq 1 "$PASSES"); do
    echo "pass $p: clock $(clock) MHz" >> out/clock.txt
    "$RSCRIPT" suite.R          2>/dev/null | tr -d '\r' > "out/r_suite_$p.txt"
    "$R2_BIN"  suite.R          2>/dev/null | tr -d '\r' > "out/r2_suite_$p.txt"
    RAYON_NUM_THREADS=1 "$R2_BIN" suite.R          2>/dev/null | tr -d '\r' > "out/r2one_suite_$p.txt"
    "$RSCRIPT" ../linalg_vs_r.R 2>/dev/null | tr -d '\r' > "out/r_linalg_$p.txt"
    "$R2_BIN"  ../linalg_vs_r.R 2>/dev/null | tr -d '\r' > "out/r2_linalg_$p.txt"
    RAYON_NUM_THREADS=1 "$R2_BIN" ../linalg_vs_r.R 2>/dev/null | tr -d '\r' > "out/r2one_linalg_$p.txt"
    echo "pass $p done: clock $(clock) MHz" >> out/clock.txt
done

# linalg lines are name=ms; give them the suite's form
for f in out/*_linalg_*.txt; do sed -i -E 's/^([a-z_]+)=/linalg_\1.ms=/' "$f"; done

awk -F= '
function med(s,   a, n, i, j, t) {
    n = split(s, a, " ")
    for (i = 1; i <= n; i++) for (j = i + 1; j <= n; j++) if (a[j] + 0 < a[i] + 0) { t = a[i]; a[i] = a[j]; a[j] = t }
    return (n % 2) ? a[(n + 1) / 2] : (a[n / 2] + a[n / 2 + 1]) / 2
}
function rng(s,   a, n, i, lo, hi) {
    n = split(s, a, " "); lo = hi = a[1]
    for (i = 2; i <= n; i++) { if (a[i] + 0 < lo + 0) lo = a[i]; if (a[i] + 0 > hi + 0) hi = a[i] }
    return (lo == hi) ? fmt(lo) : fmt(lo) "–" fmt(hi)
}
function times(q) { return (q >= 1) ? sprintf("**%.2f×**", q) : sprintf("%.2f×", q) }
function fmt(x) { return (x + 0 >= 100) ? sprintf("%.0f", x) : (x + 0 >= 10) ? sprintf("%.1f", x) : sprintf("%.2f", x) }
{
    side = (FILENAME ~ /\/r2one_/) ? "one" : (FILENAME ~ /\/r2_/) ? "r2" : "r"
    split($1, k, "."); name = k[1]; kind = k[2]
    if (!(name in seen)) { seen[name] = 1; order[++n] = name }
    if (kind == "ms" && $2 != "NA") ms[side, name] = ms[side, name] " " $2
    if (kind == "chk") chk[side, name] = $2
}
END {
    print "| Row | R ms | R2 one core ms | R2 all cores ms | R/R2 one core | R/R2 all cores | agree |"
    print "|---|---:|---:|---:|---:|---:|---|"
    for (i = 1; i <= n; i++) {
        nm = order[i]; a = ms["r", nm]; b = ms["r2", nm]; c = ms["one", nm]
        if (a == "" || b == "" || c == "") { printf "| %s | %s | %s | %s | — | — | — |\n", nm, (a == "" ? "NA" : rng(a)), (c == "" ? "NA" : rng(c)), (b == "" ? "NA" : rng(b)); continue }
        ag = "—"
        if (("r", nm) in chk) {
            x = chk["r", nm]; y = chk["r2", nm]
            if (x == y) ag = "identical"
            else { d = (x - y) / (x == 0 ? 1 : x); if (d < 0) d = -d; ag = sprintf("%.0e", d) }
        }
        printf "| %s | %s | %s | %s | %s | %s | %s |\n", nm, rng(a), rng(c), rng(b), times(med(a) / med(c)), times(med(a) / med(b)), ag
    }
}' out/r_suite_*.txt out/r2one_suite_*.txt out/r2_suite_*.txt out/r_linalg_*.txt out/r2one_linalg_*.txt out/r2_linalg_*.txt > out/table.md
cat out/clock.txt
cat out/table.md
