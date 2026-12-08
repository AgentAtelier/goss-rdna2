#!/usr/bin/env bash
# Launch bin/goss-server using one of the 7 release roster presets.
# Zero hardcoded machine paths; resolves all artifacts relative to repo root.
#
# Usage:
#   ./presets/launch.sh <preset> [--dry-run] [extra goss-server args...]
#   PRESET=<preset> ./presets/launch.sh [--dry-run] [extra goss-server args...]
#   ./presets/launch.sh --list
set -Eeuo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/.." && pwd)"

list_presets() {
    for f in "$HERE"/*.env; do
        basename "$f" .env
    done | sort
}

usage() {
    cat <<'EOF'
Usage:
  ./presets/launch.sh <preset> [--dry-run] [extra goss-server flags...]
  PRESET=<preset> ./presets/launch.sh [--dry-run] [extra goss-server flags...]
  ./presets/launch.sh --list

Presets:
  a4-dflash      W4_H1024 + W4A4 + Paged Q8/Q8 + DFlash2 + SAM (primary daily/code)
  a4-mtp         W4_H1024 + W4A4 + Paged Q8/Q8 + Native MTP k=2 + SAM (long-pool prose)
  mallard        Obit-Mallard W4_H1024 + .g2ml MLA + W8 o + DFlash2 + SAM (128K VRAM)
  vnext          DaisyRose W4_H1024 + distilled .g2ml MLA + W8 o + MTP + MALL-DMTP + SAM
  oracle         W4_H1024 + W8_ROW head + W4A8 FP32 P@V + W8 GQA kvo (reference baseline)
  nl4-precision  NL4-I8-G256 v2 + W8 GQA kvo + FP32 P@V + Native MTP k=2 + SAM
  minimal        W4_H1024 + W4A4 + Paged Q8/Q8 + SAM (max standalone pool)

Environment toggles:
  BENCH_Q5=1         Sets REASONING_EFFORT=xhigh THINKING_BUDGET=32768 DEFAULT_MAX_TOKENS=32768
  SPEED_ACTIVE8K=1   Sets ACTIVE=8192 (recommended speed profile for <=96K tranches)
  NO_SHA256=1        Passes --no-sha256 for fast warm restarts
  HOST / PORT / CTX / POOL / ACTIVE / SPARSE_PREFILL / UB / MAX_DRAFT / REASONING_FORMAT
EOF
}

if [[ $# -ge 1 ]]; then
    case "$1" in
        --help|-h) usage; exit 0 ;;
        --list|-l) list_presets; exit 0 ;;
    esac
fi

if [[ $# -ge 1 && "${1#-}" == "$1" ]]; then
    PRESET="$1"
    shift
else
    PRESET="${PRESET:-a4-dflash}"
fi

ENV_FILE="$HERE/$PRESET.env"
if [[ ! -f "$ENV_FILE" ]]; then
    echo "[launch.sh] Unknown preset '$PRESET'. Available:" >&2
    list_presets >&2
    exit 2
fi

# Detect --dry-run in extra args so dry-run runs purely on CPU without touching GPU devices.
is_dry_run=0
for arg in "$@"; do
    if [[ "$arg" == "--dry-run" ]]; then
        is_dry_run=1
        break
    fi
done

if [[ $is_dry_run -eq 1 ]]; then
    export ROCR_VISIBLE_DEVICES=""
    export HIP_VISIBLE_DEVICES=""
    export CUDA_VISIBLE_DEVICES=""
    export HSA_OVERRIDE_GFX_VERSION=""
else
    unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HSA_OVERRIDE_GFX_VERSION
    if [[ -n "${ROCR_VISIBLE_DEVICES:-}" ]]; then
        export ROCR_VISIBLE_DEVICES
    fi
    export HSA_ENABLE_COREDUMP=0
fi

# shellcheck source=/dev/null
source "$ENV_FILE"

if [[ ${BENCH_Q5:-0} == 1 ]]; then
    REASONING_EFFORT="${REASONING_EFFORT:-xhigh}"
    THINKING_BUDGET="${THINKING_BUDGET:-32768}"
    DEFAULT_MAX_TOKENS="${DEFAULT_MAX_TOKENS:-32768}"
fi

if [[ ${SPEED_ACTIVE8K:-0} == 1 ]]; then
    ACTIVE=8192
fi

SERVER_BIN="${SERVER_BIN:-$REPO_ROOT/bin/goss-server}"
if [[ ! -x "$SERVER_BIN" ]]; then
    echo "[launch.sh] Missing server binary: $SERVER_BIN (run 'make server' first)" >&2
    exit 1
fi

for req_path in "$MODEL" "$TOKENIZER" "${MALLARD_MODEL:-}" "${W8_GQA_SIDECAR:-}" "${MTP_MODEL:-}" "${DMTP_MODEL:-}"; do
    if [[ -n "$req_path" && ! -f "$req_path" ]]; then
        echo "[launch.sh] Missing artifact for preset '$PRESET': $req_path" >&2
        exit 1
    fi
done

cmd=(
    "$SERVER_BIN"
    --model "$MODEL"
    --tokenizer "$TOKENIZER"
    --trunk "${TRUNK:-auto}"
    --host "${HOST:-127.0.0.1}"
    --port "${PORT:-8080}"
    --ctx "${CTX:-163840}"
    --pool "${POOL:-auto}"
    --active "${ACTIVE:-16384}"
    --sparse-prefill "${SPARSE_PREFILL:-16384}"
    --ub "${UB:-512}"
)

[[ -n ${PREFILL_A4:-} ]] && cmd+=(--prefill-a4 "$PREFILL_A4")
[[ -n ${PREFILL_PV:-} ]] && cmd+=(--prefill-pv "$PREFILL_PV")
[[ -n ${PREFILL_FLUSH:-} ]] && cmd+=(--prefill-flush "$PREFILL_FLUSH")
[[ -n ${MALLARD_MODEL:-} ]] && cmd+=(--mallard "$MALLARD_MODEL")
[[ ${MALLARD_IDX_INT8:-} == 1 ]] && cmd+=(--mallard-idx-int8)
[[ ${MALLARD_IDX_INT8:-} == 0 ]] && cmd+=(--no-mallard-idx-int8)
[[ -n ${MALLARD_BLOCK_TOPK:-} ]] && cmd+=(--mallard-block-topk "$MALLARD_BLOCK_TOPK")
[[ -n ${W8_GQA_SIDECAR:-} ]] && cmd+=(--w8-gqa "$W8_GQA_SIDECAR")
[[ -n ${W8_GQA_SIDECAR:-} && -n ${W8_GQA_MODE:-} ]] && cmd+=(--w8-gqa-mode "$W8_GQA_MODE")
[[ -n ${MTP_MODEL:-} ]] && cmd+=(--mtp "$MTP_MODEL")
[[ -n ${MTP_STEPS:-} ]] && cmd+=(--mtp-steps "$MTP_STEPS")
[[ -n ${DMTP_MODEL:-} ]] && cmd+=(--dmtp "$DMTP_MODEL")
[[ -n ${MAX_DRAFT:-} ]] && cmd+=(--max-draft "$MAX_DRAFT")
[[ ${SAM:-} == 1 ]] && cmd+=(--sam)
[[ ${SAM:-} == 0 ]] && cmd+=(--no-sam)
[[ -n ${SAM_MIN_MATCH:-} ]] && cmd+=(--sam-min-match "$SAM_MIN_MATCH")
[[ ${GPU_TOPK:-1} == 1 ]] && cmd+=(--gpu-topk) || cmd+=(--no-gpu-topk)
[[ ${GPU_PREFILL_TOPK:-1} == 1 ]] && cmd+=(--gpu-prefill-topk) || cmd+=(--no-gpu-prefill-topk)
[[ ${ADAPTIVE_DRAFT:-1} == 1 ]] && cmd+=(--adaptive-draft) || cmd+=(--no-adaptive-draft)
[[ -n ${REASONING_EFFORT:-} ]] && cmd+=(--default-reasoning-effort "$REASONING_EFFORT")
[[ -n ${THINKING_BUDGET:-} ]] && cmd+=(--default-thinking-budget "$THINKING_BUDGET")
[[ -n ${DEFAULT_MAX_TOKENS:-} ]] && cmd+=(--default-max-tokens "$DEFAULT_MAX_TOKENS")
[[ -n ${REASONING_FORMAT:-} ]] && cmd+=(--reasoning-format "$REASONING_FORMAT")
[[ ${NO_SHA256:-0} == 1 ]] && cmd+=(--no-sha256)

exec "${cmd[@]}" "$@"
