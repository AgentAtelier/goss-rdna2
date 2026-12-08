#!/usr/bin/env bash
# Kernel-level attribution of a `--active` wall-clock difference on an idle GPU.
#
#   ./tools/run_kernel_trace.sh [OUT_DIR] [ACTIVES]
#
#   ACTIVES default "8192,16384": one process per active, all at the same populated length.
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ROCM="${ROCM_PATH:-/opt/rocm}"
DRM_DEV="${GOSS_DRM_DEV:-/sys/bus/pci/devices/0000:0a:00.0}"
BIN="${KT_BIN:-${ROOT}/bin/goss-eval}"
PROF="${ROCM}/bin/rocprofv3"
DIFF="${SCRIPT_DIR}/diff_kernel_trace.py"

OUT="${1:-${ROOT}/results/kerneltrace-$(date -u +%Y%m%dT%H%M%SZ)}"
ACTIVES="${2:-8192,16384}"
POOL="${KT_POOL:-40960}"
POPULATES="${KT_POPULATE:-8192}"
WARMUP="${KT_WARMUP:-320}"
STEPS="${KT_STEPS:-64}"
ROUNDS="${KT_ROUNDS:-1}"

[[ -d "${DRM_DEV}" ]] || { echo "ERROR: PCI 0000:0a:00.0 not found" >&2; exit 1; }
[[ -x "${BIN}" ]] || { echo "ERROR: ${BIN} not built" >&2; exit 1; }
[[ -x "${PROF}" ]] || { echo "ERROR: rocprofv3 not found at ${PROF}" >&2; exit 1; }
mkdir -p "${OUT}"

unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HSA_OVERRIDE_GFX_VERSION
export ROCR_VISIBLE_DEVICES=1
export HSA_ENABLE_COREDUMP=0

vram_used() { cat "${DRM_DEV}/mem_info_vram_used"; }
gtt_used()  { cat "${DRM_DEV}/mem_info_gtt_used"; }

{
    echo "command: rocprofv3 --kernel-trace -f csv -- $(basename "${BIN}") pool=${POOL} populates=${POPULATES} warmup=${WARMUP} steps=${STEPS} rounds=${ROUNDS}"
    echo "actives: ${ACTIVES}"
    echo "rocprofv3: $("${PROF}" --version 2>&1 | head -1)"
    echo "pins: ROCR_VISIBLE_DEVICES=1; HIP_VISIBLE_DEVICES/CUDA_VISIBLE_DEVICES/HSA_OVERRIDE_GFX_VERSION unset"
} > "${OUT}/command.txt"

VRAM0=$(vram_used); GTT0=$(gtt_used)
echo "[preflight] $(date -u +%Y-%m-%dT%H:%M:%SZ) vram_used=${VRAM0} B gtt_used=${GTT0} B" | tee "${OUT}/preflight.txt"
(( VRAM0 <= 268435456 )) || { echo "ERROR: GPU not idle (vram_used=${VRAM0} B > 256 MiB)" | tee -a "${OUT}/preflight.txt" >&2; exit 2; }

act1=$(echo "${ACTIVES}" | cut -d, -f1)
act2=$(echo "${ACTIVES}" | cut -d, -f2)
status=0
for populate in ${POPULATES//,/ }; do
    for active in ${ACTIVES//,/ }; do
        d="${OUT}/p${populate}_a${active}"
        mkdir -p "${d}"
        echo "" | tee -a "${OUT}/run.txt"
        echo "=== populate ${populate}, active ${active}: profiling (profile overhead is expected) ===" | tee -a "${OUT}/run.txt"
        "${PROF}" -d "${d}" --kernel-trace -f csv -o trace \
            -- "${BIN}" --label "KT${populate}_a${active}" --pool "${POOL}" --populate "${populate}" \
               --active "${active}" --warmup "${WARMUP}" --steps "${STEPS}" --rounds "${ROUNDS}" \
            > "${d}/stdout.txt" 2> "${d}/stderr.txt" || status=$?
        cat "${d}/stdout.txt" >> "${OUT}/run.txt"
        rows=$(find "${d}" -name '*.csv' -type f -exec cat {} + 2>/dev/null | wc -l)
        echo "populate ${populate} active ${active}: eval_exit=${status} csv_rows=${rows}" | tee -a "${OUT}/run.txt"
        [[ ${rows} -gt 100 ]] || { echo "ERROR: no kernel trace rows for ${populate}/${active}" >&2; exit 3; }
        sparse_rows=$(grep -c 'score_pages_meankey' "${d}"/trace_kernel_trace.csv 2>/dev/null || true)
        echo "SPARSE_PATHS populate=${populate} active=${active} score_pages_dispatches=${sparse_rows:-0}" | tee -a "${OUT}/sparse_paths.txt"
    done
    if [[ -d "${OUT}/p${populate}_a${act1}" && -d "${OUT}/p${populate}_a${act2}" ]]; then
        python3 "${DIFF}" "${OUT}/p${populate}_a${act1}" "${OUT}/p${populate}_a${act2}" \
            --label-a "active=${act1}" --label-b "active=${act2}" \
            --min-ms 0.02 > "${OUT}/diff_p${populate}.txt" 2>&1 || true
    fi
done
cat "${OUT}"/sparse_paths.txt
echo ""
for f in "${OUT}"/diff_p*.txt; do echo "### $f"; sed -n '/decode kernel time/p;/score_pages/p' "$f"; done
[[ $(echo "${POPULATES}" | tr ',' '\n' | wc -l) -gt 1 ]] && echo "full diffs: ${OUT}/diff_p<populate>.txt"

GTT1=$(gtt_used)
echo "[postflight] $(date -u +%Y-%m-%dT%H:%M:%SZ) vram_used=$(vram_used) B gtt_used=${GTT1} B gtt_delta=$(( GTT1 - GTT0 )) B" | tee -a "${OUT}/postflight.txt"
pgrep -a -f 'goss-ctxtax-eval|rocprofv3' > "${OUT}/stray.txt" 2>&1 || true
exit 0
