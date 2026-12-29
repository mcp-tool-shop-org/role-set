#!/usr/bin/env bash
# Window 1 split across two VMs side by side, run from the rig in WSL Ubuntu:
#   MSYS_NO_PATHCONV=1 wsl -d Ubuntu -e bash -l scripts/colab/pin_window_split.sh --max-rate <u/hr> --shape <standard|high-mem> <out dir>
# VM "pinb" (A100 by default): build llama-server, pin and smoke the maker GGUFs (PIN_ROLE=build).
# VM "pinc" (CPU High-RAM by default; or PIN_CONVERT_GPU): convert BF16 models to Q8_0 and hash them (PIN_ROLE=convert).
# Both windows run through smoke_window.sh with distinct session names, output directories, and per-window spend caps:
# own-session-only teardown (never stops neighbour sessions), live-rate/elapsed-time cap guard, shared open lock, shape
# verification, timeout --kill-after bounds, update-banner suppression, and token scrubbing.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=scripts/colab/lock_common.sh
source "$here/lock_common.sh"

refuse() {
  local code="$1"
  shift
  echo "REFUSED ${code}: $*" >&2
  exit 2
}

BUILD_ARGS=()
CONVERT_ARGS=()
CHECK_ONLY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --max-rate|--build-max-rate)
      [ $# -ge 2 ] || refuse ARG_MISSING "$1 requires a value"
      BUILD_ARGS+=(--max-rate "$2")
      shift 2
      ;;
    --max-rate=*)
      BUILD_ARGS+=("$1")
      shift
      ;;
    --build-max-rate=*)
      BUILD_ARGS+=(--max-rate "${1#--build-max-rate=}")
      shift
      ;;
    --convert-max-rate)
      [ $# -ge 2 ] || refuse ARG_MISSING "$1 requires a value"
      CONVERT_ARGS+=(--max-rate "$2")
      shift 2
      ;;
    --convert-max-rate=*)
      CONVERT_ARGS+=(--max-rate "${1#--convert-max-rate=}")
      shift
      ;;
    --shape|--build-shape)
      [ $# -ge 2 ] || refuse ARG_MISSING "$1 requires a value"
      BUILD_ARGS+=(--shape "$2")
      shift 2
      ;;
    --shape=*)
      BUILD_ARGS+=("$1")
      shift
      ;;
    --build-shape=*)
      BUILD_ARGS+=(--shape "${1#--build-shape=}")
      shift
      ;;
    --convert-shape)
      [ $# -ge 2 ] || refuse ARG_MISSING "$1 requires a value"
      CONVERT_ARGS+=(--shape "$2")
      shift 2
      ;;
    --convert-shape=*)
      CONVERT_ARGS+=(--shape "${1#--convert-shape=}")
      shift
      ;;
    --check-only)
      CHECK_ONLY=1
      shift
      ;;
    --)
      shift
      break
      ;;
    -*)
      refuse UNKNOWN_FLAG "unknown option $1 (usage: pin_window_split.sh [--max-rate <u/hr>] [--shape standard|high-mem] [--convert-max-rate <u/hr>] [--convert-shape standard|high-mem] [--check-only] <out dir>)"
      ;;
    *)
      break
      ;;
  esac
done

OUT="${1:?usage: pin_window_split.sh [--max-rate <u/hr>] [--shape standard|high-mem] [--check-only] <out dir>}"
mkdir -p "$OUT/build" "$OUT/convert"

BUILD_GPU="${PIN_BUILD_GPU:-${PIN_GPU:-A100}}"
CONVERT_GPU="${PIN_CONVERT_GPU:-CPU}"
BUILD_SESSION="${PIN_BUILD_SESSION:-pinb}"
CONVERT_SESSION="${PIN_CONVERT_SESSION:-pinc}"
if [ "$BUILD_SESSION" = "$CONVERT_SESSION" ]; then
  refuse SESSION_COLLISION "PIN_BUILD_SESSION and PIN_CONVERT_SESSION must differ (both are '$BUILD_SESSION')"
fi

BUILD_CAP="${PIN_BUILD_CAP_UNITS:-${PIN_CAP_UNITS:-7}}"
CONVERT_CAP="${PIN_CONVERT_CAP_UNITS:-${PIN_CAP_UNITS:-7}}"
WALL_S="${PIN_WALL_S:-4800}"
OPEN_LOCK="${PIN_OPEN_LOCK:-/tmp/colab-window-open.lock}"

run_build() {
  local extra=("$@")
  local build_env=(
    PIN_SKIP_BINARY=1
    PIN_ROLE=build
    PIN_GPU="$BUILD_GPU"
    PIN_SESSION="$BUILD_SESSION"
    PIN_CAP_UNITS="$BUILD_CAP"
    PIN_WALL_S="$WALL_S"
    PIN_OPEN_LOCK="$OPEN_LOCK"
    PIN_DOWNLOADS="${PIN_BUILD_DOWNLOADS:-pin-result.json llama-server lib.tar generations.jsonl}"
  )
  [ -n "${PIN_BUILD_HIGH_MEM:-}" ] && build_env+=(PIN_HIGH_MEM="$PIN_BUILD_HIGH_MEM")
  [ -n "${PIN_BUILD_MAX_RATE:-}" ] && build_env+=(PIN_MAX_RATE="$PIN_BUILD_MAX_RATE")
  [ -n "${PIN_BUILD_CAP_MARGIN:-}" ] && build_env+=(PIN_CAP_MARGIN="$PIN_BUILD_CAP_MARGIN")
  env "${build_env[@]}" \
    bash "$here/smoke_window.sh" "${BUILD_ARGS[@]+"${BUILD_ARGS[@]}"}" "${extra[@]+"${extra[@]}"}" /dev/null "$OUT/build"
}

run_convert() {
  local extra=("$@")
  local env_opts=() env_vars=(
    PIN_SKIP_BINARY=1
    PIN_ROLE=convert
    PIN_GPU="$CONVERT_GPU"
    PIN_SESSION="$CONVERT_SESSION"
    PIN_CAP_UNITS="$CONVERT_CAP"
    PIN_WALL_S="$WALL_S"
    PIN_OPEN_LOCK="$OPEN_LOCK"
    PIN_DOWNLOADS="${PIN_CONVERT_DOWNLOADS:-pin-result.json}"
  )
  if [ "$CONVERT_GPU" = CPU ]; then
    env_vars+=(PIN_HIGH_MEM="${PIN_CONVERT_HIGH_MEM:-1}")
    if [ -n "${PIN_CONVERT_MAX_RATE:-}" ]; then
      env_vars+=(PIN_MAX_RATE="$PIN_CONVERT_MAX_RATE")
    else
      env_opts+=(-u PIN_MAX_RATE)
    fi
  else
    [ -n "${PIN_CONVERT_HIGH_MEM:-}" ] && env_vars+=(PIN_HIGH_MEM="$PIN_CONVERT_HIGH_MEM")
    [ -n "${PIN_CONVERT_MAX_RATE:-}" ] && env_vars+=(PIN_MAX_RATE="$PIN_CONVERT_MAX_RATE")
  fi
  [ -n "${PIN_CONVERT_CAP_MARGIN:-}" ] && env_vars+=(PIN_CAP_MARGIN="$PIN_CONVERT_CAP_MARGIN")
  env "${env_opts[@]+"${env_opts[@]}"}" "${env_vars[@]}" \
    bash "$here/smoke_window.sh" "${CONVERT_ARGS[@]+"${CONVERT_ARGS[@]}"}" "${extra[@]+"${extra[@]}"}" /dev/null "$OUT/convert"
}

# Preflight both legs before opening any VM so missing rate/shape/margin fails closed with zero spend.
run_build --check-only
run_convert --check-only
if [ "$CHECK_ONLY" = 1 ]; then
  exit 0
fi

B_PID=""
C_PID=""
forward_signal() {
  local sig="$1"
  [ -n "$B_PID" ] && kill "-$sig" "$B_PID" 2>/dev/null || true
  [ -n "$C_PID" ] && kill "-$sig" "$C_PID" 2>/dev/null || true
}
trap 'forward_signal TERM' TERM
trap 'forward_signal INT' INT

t0=$(date +%s)
run_build & B_PID=$!
run_convert & C_PID=$!

b_rc=0; c_rc=0
wait "$B_PID" || b_rc=$?
wait "$C_PID" || c_rc=$?
echo "both done (build_rc=$b_rc convert_rc=$c_rc), wall=$(( $(date +%s)-t0 ))s"

for f in llama-server lib.tar generations.jsonl; do
  [ -f "$OUT/build/$f" ] && cp -f "$OUT/build/$f" "$OUT/$f"
done
[ -f "$OUT/llama-server" ] && sha256sum "$OUT/llama-server"

if [ "$b_rc" -ne 0 ]; then exit "$b_rc"; fi
exit "$c_rc"
