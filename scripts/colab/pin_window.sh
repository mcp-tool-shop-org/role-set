#!/usr/bin/env bash
# Window 1 (pinning), run from the rig in WSL Ubuntu, where the colab CLI is installed:
#   MSYS_NO_PATHCONV=1 wsl -d Ubuntu -e bash -l scripts/colab/pin_window.sh --max-rate <u/hr> --shape <standard|high-mem> <out dir>
# Delegates to smoke_window.sh so Window 1 inherits the shared Colab safety contract: own-session-only teardown (never
# stops neighbour sessions), live-rate/elapsed-time spend cap, shared open lock, shape verification, timeout --kill-after
# bounds, update-banner suppression, and token scrubbing.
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

PASS_ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --max-rate|--shape)
      [ $# -ge 2 ] || refuse ARG_MISSING "$1 requires a value"
      PASS_ARGS+=("$1" "$2")
      shift 2
      ;;
    --max-rate=*|--shape=*|--check-only)
      PASS_ARGS+=("$1")
      shift
      ;;
    --)
      shift
      break
      ;;
    -*)
      refuse UNKNOWN_FLAG "unknown option $1 (usage: pin_window.sh [--max-rate <u/hr>] [--shape standard|high-mem] [--check-only] <out dir>)"
      ;;
    *)
      break
      ;;
  esac
done

OUT="${1:?usage: pin_window.sh [--max-rate <u/hr>] [--shape standard|high-mem] [--check-only] <out dir>}"
export PIN_SKIP_BINARY=1
export PIN_ROLE="${PIN_ROLE:-all}"
export PIN_SESSION="${PIN_SESSION:-pin}"
export PIN_CAP_UNITS="${PIN_CAP_UNITS:-7}"
export PIN_WALL_S="${PIN_WALL_S:-4800}"
export PIN_DOWNLOADS="${PIN_DOWNLOADS:-pin-result.json llama-server lib.tar}"

exec bash "$here/smoke_window.sh" "${PASS_ARGS[@]+"${PASS_ARGS[@]}"}" /dev/null "$OUT"
