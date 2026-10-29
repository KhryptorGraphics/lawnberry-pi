#!/bin/sh
# Measure the SPI bus occupancy split on the Libre Alta.
#
# WHY: the payload page transfers account for only ~15.6 % of the bus
# (1,360 B at 16 MHz = 688 us of a 4,406 us page interval), so the host
# spends most of its wall clock NOT on the bus. Two things could explain
# that, and they have opposite consequences:
#
#   (a) the payload's idle gaps dominate -> the host is waiting on the AIR,
#       and the rate-dependent retry gap is the cause of the throughput
#       ceiling;
#   (b) the small IRQ-driven reads dominate -> the ~16,500/s interrupt
#       storm is starving the payload path, and the storm is the shared
#       cause of both directions' equal deficit.
#
# This script measures which. It pairs the kernel's spi_transfer_start /
# spi_transfer_stop tracepoints per CPU, buckets the transfers by length,
# and reports the bus-busy fraction of the window for each bucket.
#
# USAGE (on the Alta, as root):
#   sudo sh ~/halow/halow-bus-split.sh [AP_IP] [UPLOAD_SECONDS]
#   sudo sh ~/halow/halow-bus-split.sh --selftest      # parser self-test
#
# READ THE OUTPUT CAREFULLY: if the paired-transfer count is far below
# thousands, the tracepoints did not fire for this driver and the result
# must NOT be read as "no bus contention". That is an empty histogram,
# not a measurement.

set -u

SELFTEST=0
AP_IP=""
SECS=20
case "${1:-}" in
  --selftest) SELFTEST=1 ;;
  *) AP_IP="${1:-192.168.1.235}"; SECS="${2:-20}" ;;
esac

TR=/sys/kernel/debug/tracing
EV_START=$TR/events/spi/spi_transfer_start
EV_STOP=$TR/events/spi/spi_transfer_stop
OUT=${OUT:-/tmp/bus-split}
TRACE=$OUT.trace
PAIRS=$OUT.pairs
PAIRS_RAW=$OUT.pairs.raw

say() { echo "=== $* ==="; }

# --------------------------------------------------------------- extraction
# ONE awk program, used by BOTH the self-test and the real run.
#
# `kind` is cleared on EVERY line before the match rules run: leaving it set
# after one event would emit every following header/blank line as a spurious
# start event, flooding the raw file and corrupting the per-CPU stack.
#
# The timestamp is printed with "%.9f" explicitly: awk's default OFMT is
# "%.6g", which keeps only 6 SIGNIFICANT digits - a 1234-second timestamp
# would print as 1234.57, i.e. 10 ms resolution. The durations being measured
# are tens of microseconds, so that truncation would silently flatten the
# whole histogram.
EXTRACT_AWK='
  { kind="" }
  /spi_transfer_start:/ { kind="S" }
  /spi_transfer_stop:/  { kind="E" }
  kind != "" {
    cpu=""
    if (match($0, /\[[0-9]+\]/)) { c = substr($0, RSTART+1, RLENGTH-2); cpu = c+0 }
    ts=""
    for (i=1; i<=NF; i++) { if ($i ~ /^[0-9]+\.[0-9]+:$/) { ts = substr($i, 1, length($i)-1)+0 } }
    len=0
    if (match($0, /len=[0-9]+/)) { len = substr($0, RSTART+4, RLENGTH-4)+0 }
    if (cpu != "" && ts != "") printf "%d %.9f %s %d\n", cpu, ts, kind, len
  }'

extract() { awk "$EXTRACT_AWK" "$1"; }

# ------------------------------------------------------------------ parser
# ONE implementation, used by BOTH the self-test and the real run, so the
# self-test verifies the production path.
#
# Input : <cpu> <timestamp-seconds> <S|E> <len>
# Output: PAIRS <n>
#         UNMATCHED <n>
#         BUCKET <name> <microseconds> <count>
#
# Durations are accumulated in whole MICROSECONDS: the trace timestamps are
# fractional SECONDS, so the difference must be scaled before it is used as
# an integer (otherwise every duration truncates to 0 and the script reports
# a confident "0.000 s bus-busy" on a perfectly good trace).
# The bucket name is computed ONCE and used for both the time sum and the
# count, so the two can never drift apart.
parse() {
  awk '
    { cpu=$1; ts=$2+0; kind=$3; len=$4+0
      # The span must be tracked with a LINE counter, not the pair counter:
      # `n` counts completed pairs, so it is still 0 on the second line and
      # `first` would keep being overwritten.
      if (lines == 0 || ts < first) first = ts
      if (lines == 0 || ts > last)  last  = ts
      lines++
      if (kind=="S") { top[cpu]++; st[cpu,top[cpu]]=ts; sl[cpu,top[cpu]]=len }
      else if (kind=="E") {
        if (top[cpu] > 0) {
          d = int((ts - st[cpu,top[cpu]]) * 1000000 + 0.5)
          l = sl[cpu,top[cpu]]
          top[cpu]--
          n++
          if      (l <= 32)   bk="small<=32"
          else if (l <= 128)  bk="mid<=128"
          else if (l <= 2048) bk="page<=2048"
          else                bk="xlarge>2048"
          b[bk] += d
          c[bk] += 1
        } else un++
      }
    }
    END {
      printf "PAIRS %d\n", n+0
      printf "UNMATCHED %d\n", un+0
      # The window comes from the data, not from the requested duration: if
      # the upload stalls or ends early, dividing by the REQUESTED seconds
      # understates every percentage and can flip the conclusion.
      if (n+0 > 0) printf "SPAN %.6f\n", last - first
      for (k in b) printf "BUCKET %s %d %d\n", k, b[k]+0, c[k]+0
    }' "$1"
}

# ---------------------------------------------------------------- selftest
if [ "$SELFTEST" = 1 ]; then
  say "SYNTHETIC TRACE"
  # 2 x 1360 B payload pages, 1 x 1400 B page, 2 x 8 B small reads.
  # Bucket boundaries: small<=32, mid<=128, page<=2048, xlarge>2048.
  #   -> 3 transfers land in page<=2048, 2 in small<=32, none in mid<=128.
  # Durations: 100 + 700 (the 1360s) + 800 (the 1400) = 1600 us;
  #             40 + 45 = 85 us for the small reads.
  cat > /tmp/selftest.trace <<'EOF'
0 1.000000 S 1360
0 1.000100 E 1360
0 2.000000 S 1360
0 2.000700 E 1360
1 1.500000 S 8
1 1.500040 E 8
1 3.000000 S 8
1 3.000045 E 8
1 4.000000 S 1400
1 4.000800 E 1400
2 5.000000 S 1360
2 5.000050 S 8
2 5.000500 E 8
2 5.000900 E 1360
2 6.000000 E 16
EOF
  echo "--- parser output ---"
  parse /tmp/selftest.trace > /tmp/selftest.out
  cat /tmp/selftest.out
  echo
  # ASSERT. A self-test that prints but never checks is worse than none:
  # it let a broken parser through once already.
  fail=0
  chk() { # name expected actual
    if [ "$2" = "$3" ]; then
      printf '  OK    %-18s expected=%-6s actual=%s\n' "$1" "$2" "$3"
    else
      printf '  FAIL  %-18s expected=%-6s actual=%s\n' "$1" "$2" "$3"
      fail=1
    fi
  }
  # The bucket names contain "<=" and ">", which the shell would treat as
  # redirections - pass them through a variable, never bare. An ABSENT bucket
  # must print 0, not an empty string, or "this bucket should be empty"
  # assertions can never pass.
  bkt() { awk -v k="$1" '$1=="BUCKET" && $2==k {print $3; f=1} END {if(!f) print 0}' /tmp/selftest.out; }
  bkn() { awk -v k="$1" '$1=="BUCKET" && $2==k {print $4; f=1} END {if(!f) print 0}' /tmp/selftest.out; }
  PAGE="page<=2048"; SMALL="small<=32"; MID="mid<=128"; XL="xlarge>2048"
  # 7 starts, 8 stops -> 7 pairs and 1 unmatched (the trailing E with no S).
  chk PAIRS        7 "$(awk '/^PAIRS /{print $2}' /tmp/selftest.out)"
  chk UNMATCHED    1 "$(awk '/^UNMATCHED /{print $2}' /tmp/selftest.out)"
  # page<=2048: 1360 (100) + 1360 (700) + 1400 (800) + the NESTED 1360
  #   (5.000900 - 5.000000 = 900) = 2500 us, 4 pairs
  chk page_n       4 "$(bkn "$PAGE")"
  chk page_us   2500 "$(bkt "$PAGE")"
  # small<=32: 40 + 45 + the nested 8 (500-50=450) = 535 us, 3 pairs
  chk small_n      3 "$(bkn "$SMALL")"
  chk small_us    535 "$(bkt "$SMALL")"
  chk mid_n        0 "$(bkn "$MID")"
  chk xlarge_n     0 "$(bkn "$XL")"

  # The EXTRACTION stage is what actually runs on the board, so it gets its
  # own fixture: a raw trace with headers, blank lines and both event kinds.
  # The timestamps are REALISTIC UPTIMES (~3214 s) on purpose: with awk's
  # default OFMT ("%.6g") a timestamp that large keeps only 2 decimals, i.e.
  # 10 ms resolution, which would flatten every microsecond duration. A small
  # timestamp would hide that bug, so the fixture must not use one.
  say "extraction self-test"
  cat > /tmp/selftest.raw <<'EOF'
# tracer: nop
#
# tracer: trace_pipe
#
#      TASK-PID     CPU#  ||||    TIMESTAMP  FUNCTION
#         |         |     ||||       |         |
      1234       [002] .... 3214.567890: spi_transfer_start: len=1360
      1234       [002] .... 3214.568000: spi_transfer_stop: len=1360
      1234       [003] .... 3214.600000: sched_switch: prev_comm=swapper/0
      1234       [003] .... 3214.600025: spi_transfer_start: len=8
      1234       [003] .... 3214.600075: spi_transfer_stop: len=8

EOF
  extract /tmp/selftest.raw > /tmp/selftest.extracted
  echo "extracted:"; cat /tmp/selftest.extracted
  # 4 lines: the two SPI pairs only. The sched_switch and the comment/blank
  # lines must NOT appear - if they did, every pairing would be corrupted.
  chk extract_lines 4 "$(wc -l < /tmp/selftest.extracted | tr -d ' ')"
  chk extract_pairs 2 "$(parse /tmp/selftest.extracted | awk '/^PAIRS /{print $2}')"
  chk extract_unm    0 "$(parse /tmp/selftest.extracted | awk '/^UNMATCHED /{print $2}')"
  # A SUB-100 us duration must survive: 3214.600075 - 3214.600025 = 50 us.
  # If the timestamp precision regressed, this would read 0 and fail.
  chk extract_50us  50 "$(parse /tmp/selftest.extracted | awk '$1=="BUCKET" && $2=="small<=32" {print $3}')"
  # The window must come from the data, spanning EVERY event line:
  # 3214.600075 - 3214.567890 = 0.032185 s
  chk extract_span 0.032185 "$(parse /tmp/selftest.extracted | awk '/^SPAN /{printf "%.6f", $2}')"
  rm -f /tmp/selftest.raw /tmp/selftest.extracted
  rm -f /tmp/selftest.trace /tmp/selftest.out
  if [ "$fail" != 0 ]; then
    echo
    echo "*** SELF-TEST FAILED - the parser is not trustworthy. ***"
    exit 1
  fi
  echo
  echo "SELF-TEST PASSED"
  exit 0
fi

# ---------------------------------------------------------------- real run
[ -d "$TR" ] || { echo "no tracing at $TR - is debugfs mounted?"; exit 1; }
[ -d "$EV_START" ] || { echo "no spi_transfer_start tracepoint at $EV_START"; exit 1; }
[ -d "$EV_STOP" ]  || { echo "no spi_transfer_stop tracepoint at $EV_STOP"; exit 1; }

say "preflight"
echo "AP: $AP_IP   upload: ${SECS}s"
# The Alta has NO ssh key for the AP, so this probe usually fails. It is a
# warning, never a stall: the transfer below is what matters.
timeout 10 ssh -o ConnectTimeout=6 -o BatchMode=yes -o StrictHostKeyChecking=no \
    -o UserKnownHostsFile=/dev/null root@"$AP_IP" \
    'pgrep -af iperf3 | head -2; netstat -ltn 2>/dev/null | grep 5201 || echo "(5201 NOT listening)"' \
  2>/dev/null || echo "NOTE: cannot reach the AP from the Alta (no ssh key) - check the server from the AP itself."

echo 0 > $TR/tracing_on 2>/dev/null
echo 0 > $EV_START/enable 2>/dev/null
echo 0 > $EV_STOP/enable 2>/dev/null
# CLEAR the ring buffer BEFORE enabling the tracepoints. Without this, a
# previous capture's tail is still in the buffer and the window is wrong -
# an idle capture once came out spanning 187 s instead of 20 s.
echo 1 > $TR/trace 2>/dev/null

# Capture via trace_pipe, NOT the ring buffer. At ~16,500 SPI reads/s a 20 s
# window is ~330,000 events, ~80 B each - roughly 26 MB. A ring buffer smaller
# than that OVERRUNS, and the small reads are exactly the population dropped
# first, which would read as "payload dominates" i.e. the storm looks absent.
# trace_pipe streams the events out as they happen, so nothing is lost.
rm -f "$TRACE"
if [ -p $TR/trace_pipe ]; then
  echo "capturing via trace_pipe (streamed; nothing lost to a ring buffer)"
  cat $TR/trace_pipe > "$TRACE" &
  TPID=$!
  USE_PIPE=yes
else
  echo "NOTE: no trace_pipe - falling back to the ring buffer, which may overrun."
  echo "16384" > $TR/buffer_size_kb 2>/dev/null
  echo "buffer_size_kb now: $(cat $TR/buffer_size_kb 2>/dev/null)"
  USE_PIPE=no
fi

# Event loss is UNMEASURABLE on this kernel: there is no trace_stat/overrun
# and no per-CPU overrun/dropped column. Say so rather than reporting 0,
# which would imply the trace is complete when nothing verified it.
OVERRUN_STATE="unknown (no trace_stat/overrun and no per-CPU overrun/dropped counter on this kernel)"
OVERRUN_BEFORE=""
if [ -r $TR/trace_stat/overrun ]; then
  OVERRUN_BEFORE=$(awk '{t+=$1} END{print t+0}' $TR/trace_stat/overrun)
  OVERRUN_STATE="measurable"
fi
echo "event-loss counter: $OVERRUN_STATE"

echo 1 > $EV_START/enable
echo 1 > $EV_STOP/enable
echo 1 > $TR/tracing_on

say "upload (keep it short - the board wedges under sustained traffic)"
timeout $((SECS + 15)) iperf3 -c "$AP_IP" -p 5201 -w 256K -t "$SECS" 2>&1 | tail -4

echo 0 > $TR/tracing_on
echo 0 > $EV_START/enable
echo 0 > $EV_STOP/enable
if [ "$USE_PIPE" = yes ]; then
  sleep 1
  kill $TPID 2>/dev/null
  wait $TPID 2>/dev/null
fi

say "capturing the trace"
if [ "$USE_PIPE" != yes ]; then
  cat $TR/trace > "$TRACE" 2>/dev/null
fi
lines=$(wc -l < "$TRACE")
echo "raw trace lines: $lines"

# Overrun check: a non-zero overrun means events were DROPPED. If the small
# reads were dropped, "payload dominates" would be an ARTEFACT of the loss,
# not a measurement. If the counter does not exist, the loss is UNKNOWN.
if [ "$OVERRUN_BEFORE" != "" ]; then
  OVERRUN=$(awk '{t+=$1} END{print t+0}' $TR/trace_stat/overrun)
  echo "overrun events: $OVERRUN (was $OVERRUN_BEFORE before the capture)"
  OVERRUN_DELTA=$((OVERRUN - OVERRUN_BEFORE))
else
  OVERRUN_DELTA=""
  echo "overrun events: UNKNOWN - this kernel exposes no loss counter, so the"
  echo "                trace is an UNDERCOUNT of unknown size. The counts and"
  echo "                ratios are exact; the percentages are lower bounds."
fi

if [ "$lines" -lt 10 ]; then
  echo "*** THE TRACE IS EMPTY. ***"
  echo "*** The spi tracepoints did not fire for this driver. This is NOT a"
  echo "*** measurement and must NOT be read as 'no bus contention'."
  echo "*** The kernel's generic SPI provider may not cover morse_spi_xfer."
  echo "*** Fall back to: the carrier row's retry gap, and the IRQ rate"
  echo "*** under load vs idle (already recorded: idle is flat at ~17,400/s;"
  echo "*** under load it falls to a variable 1,100-9,000/s band with no"
  echo "*** established ordering). NOTE: the spi tracepoints capture only"
  echo "*** ~26% of the driver's reads at idle and ~77% under load, so every"
  echo "*** bus percentage from a trace capture is a LOWER BOUND."
  exit 2
fi
if [ -n "$OVERRUN_DELTA" ] && [ "$OVERRUN_DELTA" -gt 0 ]; then
  echo
  echo "*** $OVERRUN_DELTA EVENTS WERE DROPPED (ring overrun). ***"
  echo "*** The small-read population is the one that overflows first, so"
  echo "*** 'small reads dominate' could be an ARTEFACT of the loss."
  echo "*** This run is NOT conclusive. Use trace_pipe, a shorter window, or"
  echo "*** a larger buffer, and re-run."
  exit 4
fi

say "extracting cpu / timestamp / len (the SAME extract() the self-test verifies)"
extract "$TRACE" > "$PAIRS_RAW"
echo "normalised events: $(wc -l < "$PAIRS_RAW")"

say "parsing (the SAME parse() the self-test verifies)"
parse "$PAIRS_RAW" > "$PAIRS"
cat "$PAIRS"

PAIRS_N=$(awk '/^PAIRS /{print $2}' "$PAIRS")
SPAN=$(awk '/^SPAN /{print $2}' "$PAIRS")
echo
echo "--- bus occupancy over the TRACE's own span ---"
awk -v req="$SECS" '
  /^BUCKET/ { b[$2]=$3; c[$2]=$4 }
  /^SPAN /  { span = $2 }
  END {
    if (span == "") { span = req; basis = "requested duration (no span in the trace)" }
    else            { basis = "measured from the trace" }
    win = span * 1000000
    total = 0
    for (k in b) total += b[k]
    printf "  window            : %.3f s  (basis: %s; requested %s s)\n", span, basis, req
    printf "  total bus-busy    : %.3f s  (%.1f%% of the window)\n", total/1e6, 100*total/win
    for (k in b) printf "  %-16s: %8.3f s  %5.1f%% of window   %6d transfers\n", k, b[k]/1e6, 100*b[k]/win, c[k]
  }' "$PAIRS"

echo
if [ "${PAIRS_N:-0}" -lt 1000 ]; then
  echo "*** Only $PAIRS_N paired transfers - below the expected thousands. ***"
  echo "*** The tracepoints may not be firing for this driver. Do NOT read"
  echo "*** this as 'no bus contention'; re-verify before drawing a conclusion."
  echo
  echo "Fallback (both readable on the Alta, no tracing needed):"
  echo "  - the carrier row's retry gap, from mmrc_abridged_table"
  echo "  - the IRQ rate under load vs idle (idle is flat at ~17,400/s; under"
  echo "    load it falls to a variable 1,100-9,000/s band, no ordering known)"
  exit 3
fi

echo "Paired transfers: $PAIRS_N (plausible)."
echo
echo "INTERPRETATION:"
echo "  small reads (the storm's register reads) dominate the bus-busy time"
echo "    -> the storm is starving the payload path: the storm is the shared"
echo "       cause of BOTH directions' equal deficit."
echo "  payload transfers dominate, but the bus is far from 100% busy"
echo "    -> the host is waiting on the AIR: the rate-dependent retry gap"
echo "       is the cause, and the next lever is why the controller climbs"
echo "       into MCS3."
