#!/usr/bin/env bash
# Download the Shin 2018 simultaneous EEG-NIRS dataset.
#
#   Shin, J., von Lühmann, A., Kim, D.-W., Mehnert, J., Hwang, H.-J. & Müller, K.-R.
#   "Simultaneous acquisition of EEG and NIRS during cognitive tasks for an open
#   access dataset." Sci. Data 5, 180003 (2018).  doi:10.1038/sdata.2018.3
#
# This is the 26-subject n-back dataset. It is NOT the Shin 2017 dataset
# (29 subjects, motor imagery / mental arithmetic, 12.5 Hz fNIRS), which is
# frequently confused with it.
#
# Safe to re-run: downloads resume, and completed steps are skipped.
#
# Usage:   bash fetch_shin2018.sh [TARGET_DIR]

set -euo pipefail

BASE_URL="https://doc.ml.tu-berlin.de/simultaneous_EEG_NIRS"

# On AutoDL-style rentals the system disk is small (~30 GB) and the data disk is
# mounted at /root/autodl-tmp. Downloading 6.4 GB of archives plus their extracted
# contents onto the system disk will fill it.
if [[ $# -ge 1 ]]; then
    TARGET="$1"
elif [[ -d /root/autodl-tmp ]]; then
    TARGET="/root/autodl-tmp/shin2018"
else
    TARGET="${HOME}/data/shin2018"
fi

ARCHIVES="${TARGET}/archives"
mkdir -p "${ARCHIVES}"

echo "=============================================="
echo " Shin 2018 EEG-NIRS dataset"
echo " target : ${TARGET}"
echo "=============================================="

# --- disk space -------------------------------------------------------------
# 6.4 GB of archives + ~6.5 GB extracted, plus headroom.
NEED_GB=16
AVAIL_GB=$(df -BG --output=avail "${TARGET}" 2>/dev/null | tail -1 | tr -dc '0-9' || echo 0)
if [[ -n "${AVAIL_GB}" && "${AVAIL_GB}" -lt "${NEED_GB}" ]]; then
    echo "ERROR: ${AVAIL_GB} GB free at ${TARGET}, need ~${NEED_GB} GB." >&2
    echo "       Pass a path on a larger volume: bash $0 /path/on/data/disk" >&2
    exit 1
fi
echo "Disk: ${AVAIL_GB} GB available, ~${NEED_GB} GB required. OK."

# AutoDL-style rentals ship an academic-network accelerator. Pulling 5.7 GB from
# TU Berlin to a mainland datacentre is otherwise slow enough to matter.
if [[ -f /etc/network_turbo ]]; then
    # shellcheck disable=SC1091
    source /etc/network_turbo && echo "Academic network acceleration: enabled."
fi
echo

# --- download ---------------------------------------------------------------
# -c resumes a partial file, which matters on a 5.7 GB transfer from Berlin.
# --tries/--timeout keep a stalled connection from hanging the script forever.
fetch () {
    local url="$1" out="$2" expect_mb="$3"
    if [[ -s "${out}" ]]; then
        local have_mb=$(( $(stat -c%s "${out}" 2>/dev/null || stat -f%z "${out}") / 1048576 ))
        if [[ "${have_mb}" -ge "${expect_mb}" ]]; then
            echo "[skip] $(basename "${out}") already present (${have_mb} MB)"
            return 0
        fi
        echo "[resume] $(basename "${out}") at ${have_mb} MB of ~${expect_mb} MB"
    else
        echo "[get] $(basename "${out}") (~${expect_mb} MB)"
    fi
    wget -c --tries=5 --timeout=60 --progress=dot:giga -O "${out}" "${url}"
}

fetch "${BASE_URL}/NIRS/NIRS_01-26_MATLAB.zip"      "${ARCHIVES}/NIRS_01-26_MATLAB.zip"  760
fetch "${BASE_URL}/behavior.zip"                    "${ARCHIVES}/behavior.zip"             1
fetch "${BASE_URL}/EEG/EEG_01-26_MATLAB.zip"        "${ARCHIVES}/EEG_01-26_MATLAB.zip"  5670
wget -c --tries=3 --timeout=60 -q -O "${TARGET}/Dataset_description_MATLAB.pdf" \
     "${BASE_URL}/Dataset%20description_MATLAB.pdf" || \
     echo "[warn] description PDF failed; not fatal"

echo
echo "--- archive integrity ---"
for z in "${ARCHIVES}"/*.zip; do
    if unzip -tqq "${z}" 2>/dev/null; then
        echo "[ok]   $(basename "${z}")"
    else
        echo "[FAIL] $(basename "${z}") is corrupt — delete it and re-run" >&2
        exit 1
    fi
done

# Record checksums so a later run, or another machine, can prove it has the
# same bytes. Cheap now, and the alternative is an unfalsifiable claim later.
echo
echo "--- checksums (sha256) ---"
if [[ ! -s "${TARGET}/SHA256SUMS" ]]; then
    ( cd "${ARCHIVES}" && sha256sum *.zip > "${TARGET}/SHA256SUMS" )
fi
cat "${TARGET}/SHA256SUMS"

# --- extract ----------------------------------------------------------------
echo
echo "--- extract ---"
for z in "${ARCHIVES}"/*.zip; do
    name=$(basename "${z}" .zip)
    dest="${TARGET}/${name}"
    if [[ -d "${dest}" ]]; then
        echo "[skip] ${name} already extracted"
    else
        echo "[unzip] ${name}"
        mkdir -p "${dest}"
        unzip -q "${z}" -d "${dest}"
    fi
done

# --- inventory --------------------------------------------------------------
echo
echo "=============================================="
echo " Inventory"
echo "=============================================="
echo "Total size : $(du -sh "${TARGET}" | cut -f1)"
echo ".mat files : $(find "${TARGET}" -name '*.mat' | wc -l)"
echo
echo "Subject directories found:"
find "${TARGET}" -maxdepth 3 -type d -name 'subject*' -o -maxdepth 3 -type d -name 'VP*' 2>/dev/null | sort | head -30
echo
echo "First few .mat paths (check these against src/darp/data/shin2018.py):"
find "${TARGET}" -name '*.mat' | sort | head -10
echo
echo "Expected: 26 subjects. The archives contain ALL THREE experiments"
echo "(n-back, discrimination/selection response, word generation) — this project"
echo "uses only the n-back task."
echo
echo "Next: point the loader at this directory, e.g."
echo "  export DARP_DATA_ROOT=${TARGET}"
