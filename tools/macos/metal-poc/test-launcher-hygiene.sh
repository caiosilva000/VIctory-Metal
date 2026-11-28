#!/bin/sh
# C23: hermetic self-test for the tail launcher's cleanup scoping and its
# honest boot status.
#
# It starts no title, no Wine and no GPU. Everything is a short-lived Python
# decoy, a shell function and synthetic summary inputs.
#
#   (a) Cleanup scoping. The launcher's real `cleanup` runs over a fake session
#       directory whose path is carried by two decoy processes:
#         * one whose argv also names `opencode`,
#         * one that is a sibling of the reaping shell (so its parentage does
#           not prove it belongs to the run).
#       Both decoys and the test's own parent must survive. A positive control
#       then proves the reaper still TERMs a marker-named *descendant*, and
#       keeps an `opencode` descendant alive.
#   (b) Boot status. The launcher's summary classifier is extracted verbatim
#       and fed synthetic presenting / stalled / crash / D3DMetal / gate inputs;
#       the `status`, `boot_class` and exit-code mapping is asserted.
#
# Bounded: every decoy sleep is long, but all are killed within a few seconds.
set -eu

SELF_DIR="$(cd "$(dirname "$0")" && pwd)"
RUNNER="$SELF_DIR/run-title-metal.sh"
WRAPPER="$SELF_DIR/../victory-metal.sh"
START="$(date +%s)"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/launcher-hygiene-test.XXXXXXXX")"
DECOYS=""

cleanup_test() {
    trap - EXIT INT TERM HUP
    if [ -n "$DECOYS" ]; then
        for _ct_pid in $DECOYS; do
            kill -9 "$_ct_pid" 2>/dev/null || true
        done
        for _ct_pid in $DECOYS; do
            wait "$_ct_pid" 2>/dev/null || true
        done
        DECOYS=""
    fi
    rm -rf -- "$TMP"
}
trap cleanup_test EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

fail() {
    echo "FAIL: $*" >&2
    exit 1
}

# --- Static hygiene contract ----------------------------------------------
for _st_script in "$RUNNER" "$WRAPPER"; do
    [ -f "$_st_script" ] || fail "missing $_st_script"
    if grep -nE '(^|[^[:alnum:]_])pkill([^[:alnum:]_]|$)|(^|[^[:alnum:]_])killall([^[:alnum:]_]|$)' \
        "$_st_script" >/dev/null 2>&1; then
        fail "$_st_script still contains an unqualified pkill/killall"
    fi
done
grep -q '^victory_hygiene_reap_marker() {' "$RUNNER" \
    || fail "the launcher does not override the shared marker reap"
# Sourcing resolves SELF_DIR from $0, so the hook is loaded with the launcher's
# directory as the working directory.
VICTORY_LAUNCHER_HELPERS_ONLY=1 sh -c 'cd "$1" && . ./run-title-metal.sh --headless -- /usr/bin/true' \
    sh "$SELF_DIR" >/dev/null 2>&1 || fail "the helper-only test hook does not load the launcher"
echo "static_hygiene_ok=1"

# --- (a) cleanup scoping ---------------------------------------------------
MARKER="$(mktemp -d "$TMP/victory-title.XXXXXXXX")"
python3 -c 'import time; time.sleep(60)' opencode "$MARKER/decoy-a" &
DECOY_A=$!
python3 -c 'import time; time.sleep(60)' "$MARKER/decoy-b" &
DECOY_B=$!
DECOYS="$DECOY_A $DECOY_B"
sleep 0.3
kill -0 "$DECOY_A" 2>/dev/null || fail "decoy A did not start"
kill -0 "$DECOY_B" 2>/dev/null || fail "decoy B did not start"
TEST_PARENT="$PPID"

# The real cleanup: wineserver step skipped (no WINE), PID reap empty, then the
# marker reap over $WORK, session removal, and finalize exit 0.
VICTORY_HYGIENE_GRACE=1 VICTORY_LAUNCHER_HELPERS_ONLY=1 sh -c '
    cd "$1" || exit 1
    . ./run-title-metal.sh --headless -- /usr/bin/true
    set +eu
    WORK="$2"
    cleanup
' sh "$SELF_DIR" "$MARKER" >"$TMP/cleanup.log" 2>&1 \
    || fail "cleanup exited non-zero (see $TMP/cleanup.log)"
[ ! -e "$MARKER" ] || fail "cleanup did not remove its own session directory"
kill -0 "$DECOY_A" 2>/dev/null || fail "cleanup signalled a decoy whose argv names opencode"
kill -0 "$DECOY_B" 2>/dev/null || fail "cleanup signalled a non-descendant marker match"
kill -0 "$TEST_PARENT" 2>/dev/null || fail "cleanup signalled the test's own parent"
echo "cleanup_scoping_ok=1 decoys=2 parent_alive=1 session_removed=1"

# Positive control: a marker-named descendant is still reaped, while an
# `opencode` descendant is left alone.
MARKER2="$(mktemp -d "$TMP/victory-title.XXXXXXXX")"
VICTORY_HYGIENE_GRACE=1 VICTORY_LAUNCHER_HELPERS_ONLY=1 sh -c '
    selfdir=$1
    marker=$2
    python3 -c "import time; time.sleep(30)" "$marker/victim" &
    victim=$!
    python3 -c "import time; time.sleep(30)" opencode "$marker/keep" &
    keep=$!
    cd "$selfdir" || exit 1
    . ./run-title-metal.sh --headless -- /usr/bin/true
    set +eu
    victory_hygiene_reap_marker "$marker"
    wait "$victim" 2>/dev/null || true
    v=0
    kill -0 "$victim" 2>/dev/null && v=1
    k=0
    kill -0 "$keep" 2>/dev/null && k=1
    kill -9 "$keep" 2>/dev/null || true
    wait "$keep" 2>/dev/null || true
    [ "$v" = 0 ] || { echo "owned marker child survived"; exit 1; }
    [ "$k" = 1 ] || { echo "opencode child was signalled"; exit 1; }
    echo "owned_reap=1 opencode_kept=1"
' sh "$SELF_DIR" "$MARKER2" || fail "owned-child reap control failed"
rm -rf -- "$MARKER2"
echo "reap_control_ok=1"

# --- (b) boot status mapping ----------------------------------------------
CLASSIFY="$TMP/classify.py"
awk '/PENDING_SURVIVORS" <<.PY./ { on = 1; next } on && /^PY$/ { exit } on { print }' \
    "$RUNNER" >"$CLASSIFY"
[ -s "$CLASSIFY" ] || fail "cannot extract the summary classifier from $RUNNER"
python3 -m py_compile "$CLASSIFY" || fail "the extracted summary classifier does not compile"

CASE_MODE=""
CASE_WINDOW=""
CASE_GUEST_RC=""
CASE_HOST_RC=""
CASE_HOST_TERMINATED=""
CASE_TIMED_OUT=""
CASE_EXPECTED=""
CASE_SURVIVORS=""
CASE_FRAMES=""
CASE_HOST_FRAMES=""
CASE_WINDOW_PRESENTED=""
CASE_WINDOW_DRAWABLES=""
CASE_FALLBACK=""
CASE_LOADED=""
CASE_REPORT_OK=""
CASE_GUEST_FALLBACK=""
CASE_GUEST_MODULE=""

reset_case() {
    CASE_MODE=title
    CASE_WINDOW=1
    CASE_GUEST_RC=0
    CASE_HOST_RC=0
    CASE_HOST_TERMINATED=0
    CASE_TIMED_OUT=0
    CASE_EXPECTED=8
    CASE_SURVIVORS=0
    CASE_FRAMES=8
    CASE_HOST_FRAMES=900
    CASE_WINDOW_PRESENTED=600
    CASE_WINDOW_DRAWABLES=601
    CASE_FALLBACK=0
    CASE_LOADED=false
    CASE_REPORT_OK=1
    CASE_GUEST_FALLBACK=0
    CASE_GUEST_MODULE=0
}

run_case() {
    _rc_name=$1
    _rc_want_rc=$2
    _rc_want_status=$3
    _rc_want_class=$4
    _rc_dir="$TMP/$_rc_name"
    mkdir -p "$_rc_dir"
    : >"$_rc_dir/guest.log"
    : >"$_rc_dir/frames.csv"
    _rc_i=1
    while [ "$_rc_i" -le "$CASE_FRAMES" ]; do
        echo "10.0" >>"$_rc_dir/frames.csv"
        _rc_i=$((_rc_i + 1))
    done
    {
        echo "d3dmetal_fallback_count=$CASE_GUEST_FALLBACK"
        echo "guest_d3dmetal_module=$CASE_GUEST_MODULE"
        echo "measured_expected=$CASE_EXPECTED"
        echo "ok=$CASE_REPORT_OK"
        echo "reason="
    } >"$_rc_dir/report"
    printf '{"frames": %s, "window_presented": %s, "window_drawables": %s, "d3dmetal_fallback_count": %s, "d3dmetal_loaded": %s, "d3dmetal_images": []}\n' \
        "$CASE_HOST_FRAMES" "$CASE_WINDOW_PRESENTED" "$CASE_WINDOW_DRAWABLES" \
        "$CASE_FALLBACK" "$CASE_LOADED" >"$_rc_dir/telemetry.json"
    _rc_rc=0
    python3 "$CLASSIFY" "$_rc_dir/frames.csv" "$_rc_dir/report" \
        "$_rc_dir/telemetry.json" "$CASE_GUEST_RC" "$CASE_HOST_RC" \
        "$CASE_MODE" "$CASE_WINDOW" "1280x720" "$CASE_EXPECTED" \
        "$_rc_dir/summary.txt" "$CASE_HOST_TERMINATED" "$CASE_TIMED_OUT" \
        "victory-metal-host: ready port=1 window=1280x720" "$_rc_dir/guest.log" \
        "skipped" "skipped" "1" "2" "metal" "$CASE_SURVIVORS" \
        >/dev/null 2>"$_rc_dir/stderr.txt" || _rc_rc=$?
    [ -f "$_rc_dir/summary.txt" ] || fail "$_rc_name: no summary was written"
    [ "$_rc_rc" -eq "$_rc_want_rc" ] \
        || fail "$_rc_name: exit $_rc_rc, expected $_rc_want_rc ($(cat "$_rc_dir/stderr.txt"))"
    grep -qx "status=$_rc_want_status" "$_rc_dir/summary.txt" \
        || fail "$_rc_name: expected status=$_rc_want_status, got $(grep '^status=' "$_rc_dir/summary.txt")"
    grep -qx "boot_class=$_rc_want_class" "$_rc_dir/summary.txt" \
        || fail "$_rc_name: expected boot_class=$_rc_want_class, got $(grep '^boot_class=' "$_rc_dir/summary.txt")"
    grep -qx "exit_code=$_rc_want_rc" "$_rc_dir/summary.txt" \
        || fail "$_rc_name: summary exit_code does not match $_rc_want_rc"
}

# A clean windowed presenting boot: the launcher stopped the still-presenting
# window, host exit 1 followed our own guest kill, and the CSV is absent.
reset_case
CASE_FRAMES=0
CASE_TIMED_OUT=1
CASE_GUEST_RC=143
CASE_HOST_RC=1
run_case presenting-timeout 0 PASS presenting-timeout

# Same window, no presentation: a stall must stay a failure.
reset_case
CASE_FRAMES=0
CASE_TIMED_OUT=1
CASE_GUEST_RC=143
CASE_HOST_FRAMES=0
CASE_WINDOW_PRESENTED=0
CASE_WINDOW_DRAWABLES=0
run_case stalled 10 FAIL stalled

# Guest crash on its own: a nonzero guest exit is never a presenting PASS.
reset_case
CASE_FRAMES=3
CASE_GUEST_RC=1
CASE_WINDOW_PRESENTED=90
CASE_WINDOW_DRAWABLES=91
run_case crash 10 FAIL crash

# A D3DMetal fallback in the host telemetry keeps exit 11.
reset_case
CASE_FALLBACK=1
run_case d3dmetal 11 FAIL d3dmetal

# Gate mode keeps its strict semantics and is labelled, not relabelled.
reset_case
CASE_MODE=gate
CASE_WINDOW=0
run_case gate-clean 0 PASS gate
reset_case
CASE_MODE=gate
CASE_WINDOW=0
CASE_TIMED_OUT=1
CASE_GUEST_RC=143
run_case gate-timeout 10 FAIL gate

# A tracked child left alive is an orphan, not a clean boot.
reset_case
CASE_SURVIVORS=1
run_case orphan 13 FAIL orphan

ELAPSED=$(( $(date +%s) - START ))
[ "$ELAPSED" -lt 20 ] || fail "self-test took ${ELAPSED}s (limit 20s)"
echo "boot_status_ok=1 cases=7 elapsed=${ELAPSED}s"
echo "PASS: launcher hygiene and boot status self-test"
