#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

DEFAULT_DATA_DIR="${REPO_DIR}/dataset/long_term_orcid_academic_all_val2013_canon_top20000_min5_role_v2_textconf_min5"
if [[ -d "${REPO_DIR}/external/SALoM" ]]; then
  DEFAULT_SALOM_ROOT="${REPO_DIR}/external/SALoM"
else
  DEFAULT_SALOM_ROOT="$(cd "${REPO_DIR}/.." && pwd)/external/SALoM"
fi

DAT_TGN_DATA_DIR="${DAT_TGN_DATA_DIR:-${DEFAULT_DATA_DIR}}"
SALOM_ROOT="${SALOM_ROOT:-${DEFAULT_SALOM_ROOT}}"
DAT_TGN_TEST_USER_LIMIT="${DAT_TGN_TEST_USER_LIMIT:-50000}"
DAT_TGN_VAL_USER_LIMIT="${DAT_TGN_VAL_USER_LIMIT:-50000}"
PYTHON="${PYTHON:-python}"

export DAT_TGN_DATA_DIR
export SALOM_ROOT
export DAT_TGN_TEST_USER_LIMIT
export DAT_TGN_VAL_USER_LIMIT

echo "Preparing SALoM DAT_TGN validation-selection graphs..."
"${PYTHON}" "${SCRIPT_DIR}/prepare_dat_tgn_salom_official.py" \
  --data-dir "${DAT_TGN_DATA_DIR}" \
  --salom-root "${SALOM_ROOT}" \
  --task both \
  --train-until 42 \
  --horizon 1 \
  --test-user-limit "${DAT_TGN_VAL_USER_LIMIT}" \
  --company-dataset-name orcid_val2013_h1_company_valtrain \
  --role-dataset-name orcid_val2013_h1_role_valtrain

echo "Preparing SALoM DAT_TGN official M=1 test graphs..."
"${PYTHON}" "${SCRIPT_DIR}/prepare_dat_tgn_salom_official.py" \
  --data-dir "${DAT_TGN_DATA_DIR}" \
  --salom-root "${SALOM_ROOT}" \
  --task both \
  --train-until 43 \
  --horizon 1 \
  --test-user-limit "${DAT_TGN_TEST_USER_LIMIT}" \
  --company-dataset-name orcid_val2013_h1_company \
  --role-dataset-name orcid_val2013_h1_role

echo "SALoM DAT_TGN data conversion finished."
echo "Processed data root: ${SALOM_ROOT}/processed_data"
