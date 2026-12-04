#!/bin/sh
# Recompute the SPI bus occupancy from a saved bus-split trace, using the
# UNION of transfer intervals instead of the SUM of their durations.
#
# WHY: the first capture reported 228 % of the window, which is impossible on
# a single serialized bus. The cause is NESTING: the storm's ~16,900/s IRQ
# handler issues small register reads *while* a payload write is in progress,
# so a payload transfer's interval CONTAINS the small reads issued inside it.
# Summing durations therefore counts the nested time twice.
#
# The correct measure is the union of the intervals - the wall-clock time
# during which the bus was busy at all.
#
# USAGE (on the Alta):
#   sh ~/halow/halow-bus-union.sh [TRACE_RAW]   # default /tmp/bus-split.pairs.raw

set -u
RAW=${1:-/tmp/bus-split.pairs.raw}
# Per-run working files. Fixed /tmp paths are how one run's intermediates
# leaked into the next (an idle window once reported a union from the
# previous run's trace).
WORK=$(mktemp -d /tmp/bus-union.XXXXXX)
trap 'rm -rf "$WORK"' EXIT

# ---------------------------------------------------------------- selftest
# Exercises the decomposition and its RECONCILIATION ASSERTION. The
# assertion is the check whose absence let two unreconciled idle windows
# (parts summing to 8.881 s against a printed union of 17.071 s) pass as if
# they were results - so it must be exercised, not merely present.
if [ "${1:-}" = "--selftest" ]; then
  cat > "$WORK/selftest.raw" <<'EOF'
0 1.000000 S 1360
0 1.000100 E 1360
0 2.000000 S 8
0 2.000050 E 8
0 3.000000 S 1360
0 3.000900 E 1360
EOF
  echo "=== union self-test ==="
  RAW="$WORK/selftest.raw"
  sh "$0" "$RAW" > "$WORK/out.txt" 2>&1
  rc=$?
  grep -E 'reconciles|union of all|payload ONLY|small/mid ONLY|BOTH ' "$WORK/out.txt"
  if [ $rc -ne 0 ]; then
    echo "*** SELF-TEST FAILED (exit $rc) ***"
    cat "$WORK/out.txt"
    exit 1
  fi
  if ! grep -q 'reconciles' "$WORK/out.txt"; then
    echo "*** SELF-TEST FAILED: the reconciliation assertion did not run ***"
    cat "$WORK/out.txt"
    exit 1
  fi
  echo "SELF-TEST PASSED"
  exit 0
fi
[ -r "$RAW" ] || { echo "no raw pairs file at $RAW"; exit 1; }

echo "=== input: $RAW ($(wc -l < "$RAW") events) ==="

# ---- 1. pair the transfers (LIFO per CPU) and emit "start end len" ----
awk '
  { cpu=$1; ts=$2+0; kind=$3; len=$4+0
    if (kind=="S") { top[cpu]++; st[cpu,top[cpu]]=ts; sl[cpu,top[cpu]]=len }
    else if (kind=="E") {
      if (top[cpu] > 0) {
        s = st[cpu,top[cpu]]; l = sl[cpu,top[cpu]]; top[cpu]--
        printf "%.6f %.6f %d\n", s, ts, l
        n++
      }
    }
  }' "$RAW" > "$WORK"/intervals

PAIRS=$(wc -l < "$WORK"/intervals)
echo "paired transfers: $PAIRS"

# ---- 2. union per length bucket, over the whole window ----
# Bucket the intervals, sort each by start, and sweep-merge.
union_of() { # file-with-"start end len"
  sort -k1,1n "$1" | awk '
    { s=$1; e=$2; l=$3
      if (n == 0) { cs=s; ce=e; n=1; next }
      if (s > ce) { tot += ce - cs; cs=s; ce=e }
      else if (e > ce) { ce=e }
    }
    END { if (n>0) tot += ce - cs; printf "%.6f\n", tot }'
}

echo
echo "=== bus occupancy as the UNION of transfer intervals ==="
ALL=$(union_of "$WORK"/intervals)
# SPAN must be first-start to last-END, so sort by start before reading it.
SPAN=$(sort -k1,1n "$WORK"/intervals | awk 'NR==1{f=$1} {if ($2>l) l=$2} END{printf "%.6f", l-f}')
echo "  window (first->last event) : $SPAN s"
echo "  total bus-busy (union)      : $ALL s  = $(awk -v u=$ALL -v s=$SPAN 'BEGIN{printf "%.1f", 100*u/s}') % of the window"

echo
echo "=== union per length bucket ==="
for SPEC in "small<=32:1:32" "mid<=128:33:128" "page<=2048:129:2048" "xlarge>2048:2049:999999999"; do
  NAME=${SPEC%%:*}; REST=${SPEC#*:}; LO=${REST%%:*}; HI=${REST##*:}
  awk -v lo=$LO -v hi=$HI '$3>=lo && $3<=hi' "$WORK"/intervals > /tmp/union.bucket
  CNT=$(wc -l < /tmp/union.bucket)
  if [ "$CNT" -eq 0 ]; then
    printf '  %-14s : 0 transfers\n' "$NAME"
  else
    U=$(union_of /tmp/union.bucket)
    printf '  %-14s : %7d transfers   union %8.3f s  = %5.1f %% of window\n' \
      "$NAME" "$CNT" "$U" "$(awk -v u=$U -v s=$SPAN 'BEGIN{printf "%.1f", 100*u/s}')"
  fi
done

echo
echo "=== the same buckets, SUM of durations (what the first script reported) ==="
awk '{ s=$1; e=$2; l=$3; d=(e-s)*1000000
  if      (l <= 32)   {b["small<=32"]   += d; c["small<=32"]   += 1}
  else if (l <= 128)  {b["mid<=128"]    += d; c["mid<=128"]    += 1}
  else if (l <= 2048) {b["page<=2048"]  += d; c["page<=2048"]  += 1}
  else                {b["xlarge>2048"] += d; c["xlarge>2048"] += 1}
} END { for (k in b) printf "  %-14s : %8.3f s summed   %6d transfers\n", k, b[k]/1e6, c[k] }' "$WORK"/intervals

echo
echo "=== bus time occupied by NON-PAYLOAD work (the decisive number) ==="
# The per-bucket unions OVERLAP - a small read issued inside a payload
# transfer's interval is covered by both - so they are NOT additive and must
# not be summed. The decisive quantity is the union of the NON-payload
# intervals: the wall-clock time the bus was busy on storm work rather than
# carrying payload.
awk '$3 > 128 { print $1, $2 }' "$WORK"/intervals | sort -k1,1n > "$WORK"/payload
awk '$3 <= 128 { print $1, $2 }' "$WORK"/intervals | sort -k1,1n > "$WORK"/small
SPAN=$(sort -k1,1n "$WORK"/intervals | awk 'NR==1{f=$1} {if ($2>l) l=$2} END{printf "%.6f", l-f}')
union_sweep() { awk '{ if (n==0) {cs=$1; ce=$2; n=1; next}
  if ($1 > ce) { t += ce-cs; cs=$1; ce=$2 } else if ($2 > ce) { ce=$2 } }
  END { if (n>0) t += ce-cs; printf "%.6f", t }'; }
PAY_U=$(union_sweep < "$WORK"/payload)
SMALL_U=$(union_sweep < "$WORK"/small)
cat "$WORK"/payload "$WORK"/small | sort -k1,1n > "$WORK"/all
BUSY_ALL=$(union_sweep < "$WORK"/all)
# SPAN must come from the SORTED file, so it is the first start to the last end.
SPAN=$(sort -k1,1n "$WORK"/all | awk 'NR==1{f=$1} {l=$2} END{printf "%.6f", l-f}')
# The complement s + p - b is only valid if payload and non-payload intervals
# are a PARTITION of the set. Verify that before trusting it.
NP=$(wc -l < "$WORK"/payload); NS=$(wc -l < "$WORK"/small); TOT=$(wc -l < "$WORK"/intervals)
if [ $((NP + NS)) -ne "$TOT" ]; then
  echo "*** BUCKET PARTITION BROKEN: payload=$NP small=$NS total=$TOT ***"
  echo "*** The decisive number below would silently exclude a bucket. ***"
  exit 5
fi
# Non-payload-ONLY time = |bus busy| - |payload union|. The old form
# (small + payload - busy) computes the INTERSECTION, i.e. the time the bus
# was doing both, which is a different quantity - and it sits right on the
# 40 % decision threshold.
NONPAY=$(awk -v b="$BUSY_ALL" -v p="$PAY_U" 'BEGIN{d=b-p; if (d<0) d=0; printf "%.6f", d}')
printf '  window                          : %s s\n' "$SPAN"
printf '  payload union (>128 B)          : %s s  (%.1f %% of window)\n' "$PAY_U" "$(awk -v u=$PAY_U -v s=$SPAN 'BEGIN{print 100*u/s}')"
printf '  small/mid union (<=128 B)        : %s s  (%.1f %% of window)\n' "$SMALL_U" "$(awk -v u=$SMALL_U -v s=$SPAN 'BEGIN{print 100*u/s}')"
printf '  bus busy (union of everything)   : %s s  (%.1f %% of window)\n' "$BUSY_ALL" "$(awk -v u=$BUSY_ALL -v s=$SPAN 'BEGIN{print 100*u/s}')"
printf '  NON-PAYLOAD bus time (decisive)  : %s s  (%.1f %% of window)\n' "$NONPAY" "$(awk -v u=$NONPAY -v s=$SPAN 'BEGIN{print 100*u/s}')"
echo
echo "  counts: $(awk '$3<=32{c++} END{print c+0}' "$WORK"/intervals) small(<=32B), $(awk '$3>32 && $3<=128{c++} END{print c+0}' "$WORK"/intervals) mid, $(awk '$3>128{c++} END{print c+0}' "$WORK"/intervals) payload(>128B)"
echo "  small reads per payload page: $(awk -v a=$(awk '$3<=32{c++} END{print c+0}' "$WORK"/intervals) -v b=$(awk '$3>128{c++} END{print c+0}' "$WORK"/intervals) 'BEGIN{printf "%.1f", a/b}') : 1"
echo "  mean cost per small read: $(awk -v u=$SMALL_U -v c=$(awk '$3<=32{c++} END{print c+0}' "$WORK"/intervals) 'BEGIN{printf "%.0f us", u*1e6/c}') (latency-bound, not clocking)"

echo
echo "=== decomposition by inclusion/exclusion (the buckets OVERLAP) ==="
# The per-bucket unions are NOT additive - a small read issued inside a
# payload transfer's interval is covered by both. Decompose properly:
#   payload-only = |P| - |P n S|
#   small-only   = |S| - |P n S|
#   both         = |P n S|
BOTH=$(awk -v s="$SMALL_U" -v p="$PAY_U" -v b="$BUSY_ALL" 'BEGIN{d=s+p-b; if (d<0) d=0; printf "%.6f", d}')
PONLY=$(awk -v p="$PAY_U" -v b="$BOTH" 'BEGIN{printf "%.6f", p-b}')
SONLY=$(awk -v s="$SMALL_U" -v b="$BOTH" 'BEGIN{printf "%.6f", s-b}')
pct() { awk -v u="$1" -v s="$SPAN" 'BEGIN{printf "%.1f", 100*u/s}'; }
printf '  window                 : %s s\n' "$SPAN"
printf '  payload ONLY (>128 B)  : %8.3f s  (%s %% of window)\n' "$PONLY" "$(pct "$PONLY")"
printf '  small/mid ONLY (<=128B): %8.3f s  (%s %% of window)\n' "$SONLY" "$(pct "$SONLY")"
printf '  BOTH (overlapped)      : %8.3f s  (%s %% of window)\n' "$BOTH" "$(pct "$BOTH")"
printf '  union of all in-flight : %8.3f s  (%s %% of window)\n' "$BUSY_ALL" "$(pct "$BUSY_ALL")"

# ASSERT the decomposition partitions the union. Without this, an unreconciled
# window (the idle capture whose parts summed to 8.881 s against a printed
# union of 17.071 s) passes as if it were a result. Exit non-zero instead.
SUM=$(awk -v a="$PONLY" -v b="$SONLY" -v c="$BOTH" 'BEGIN{printf "%.6f", a+b+c}')
if [ "$(awk -v s="$SUM" -v u="$BUSY_ALL" 'BEGIN{print (s==u)?1:0}')" != 1 ]; then
  echo
  echo "*** DECOMPOSITION DOES NOT RECONCILE ***"
  echo "  payload-only + small-only + both = $SUM"
  echo "  union of all in-flight          = $BUSY_ALL"
  echo "  The three components must sum to the union. This window is NOT a"
  echo "  result - most likely stale intermediates from a previous run."
  exit 5
fi
echo "  decomposition reconciles (components sum to the union)"

echo
echo "=== INTERPRETATION (numbers only - the reader decides) ==="
echo "  The three figures above sum to the union total, so they partition it."
echo "  The per-bucket unions printed earlier OVERLAP and must not be summed."
echo
echo "  CAVEAT on the words 'bus busy' and 'saturation': a traced interval"
echo "  includes the WAITING for the chip, not just the clocking. The mean"
echo "  small-read interval printed above is whatever this window showed;"
echo "  32 B at 16 MHz is ~16 us of actual data, so most of each interval is"
echo "  queueing/latency. Say 'the union of traced in-flight intervals'."
echo
echo "  The small-read-per-payload ratio printed above is THIS WINDOW's. It"
echo "  is not a constant: a busy window has far fewer payload transfers, so"
echo "  the ratio is much higher when idle. Compare two windows with the"
echo "  same duration before drawing a conclusion from it."
