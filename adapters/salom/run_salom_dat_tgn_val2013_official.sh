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
DAT_TGN_SALOM_MAX_EPOCHS="${DAT_TGN_SALOM_MAX_EPOCHS:-30}"
DAT_TGN_EARLY_STOP_PATIENCE="${DAT_TGN_EARLY_STOP_PATIENCE:-6}"
DAT_TGN_MIN_EPOCHS="${DAT_TGN_MIN_EPOCHS:-3}"
DAT_TGN_GPU="${DAT_TGN_GPU:-0}"
DAT_TGN_SALOM_BATCH_SIZE="${DAT_TGN_SALOM_BATCH_SIZE:-512}"
DAT_TGN_SALOM_NUM_NEIGHBORS="${DAT_TGN_SALOM_NUM_NEIGHBORS:-20}"
DAT_TGN_SALOM_CANDIDATE_BATCH_SIZE="${DAT_TGN_SALOM_CANDIDATE_BATCH_SIZE:-2048}"
OUT_DIR="${OUT_DIR:-dat_tgn_salom_results_val2013}"
PYTHON="${PYTHON:-python}"

export DAT_TGN_DATA_DIR SALOM_ROOT DAT_TGN_TEST_USER_LIMIT DAT_TGN_VAL_USER_LIMIT
export DAT_TGN_EARLY_STOP_PATIENCE DAT_TGN_MIN_EPOCHS

bash "${SCRIPT_DIR}/run_prepare_salom_val2013_official.sh"

common_train_args=(
  --data-dir "${DAT_TGN_DATA_DIR}"
  --salom-root "${SALOM_ROOT}"
  --gpu "${DAT_TGN_GPU}"
  --num-epochs "${DAT_TGN_SALOM_MAX_EPOCHS}"
  --batch-size "${DAT_TGN_SALOM_BATCH_SIZE}"
  --num-neighbors "${DAT_TGN_SALOM_NUM_NEIGHBORS}"
  --candidate-batch-size "${DAT_TGN_SALOM_CANDIDATE_BATCH_SIZE}"
  --num-layers 2
  --num-heads 2
  --dropout 0.2
  --learning-rate 0.0001
  --max-input-sequence-length 32
)

"${PYTHON}" "${SCRIPT_DIR}/train_salom_dat_tgn.py" \
  --dataset-name orcid_val2013_h1_company_valtrain \
  "${common_train_args[@]}" \
  --early-stop-on-dat_tgn-m1 \
  --early-stop-eval-source validation \
  --early-stop-eval-time 43 \
  --test-user-limit "${DAT_TGN_VAL_USER_LIMIT}"

COMPANY_BEST_EPOCH="$("${PYTHON}" - <<'PY'
import json, os
root = os.environ["SALOM_ROOT"]
p = os.path.join(root, "saved_models", "dat_tgn_salom", "orcid_val2013_h1_company_valtrain", "SALoM_seed0", "official_train_summary.json")
print(json.load(open(p, encoding="utf-8"))["best_epoch"])
PY
)"
echo "company best epoch: ${COMPANY_BEST_EPOCH}"

"${PYTHON}" "${SCRIPT_DIR}/train_salom_dat_tgn.py" \
  --dataset-name orcid_val2013_h1_company \
  "${common_train_args[@]}" \
  --num-epochs "${COMPANY_BEST_EPOCH}" \
  --eval-after-training \
  --eval-source test \
  --eval-user-limit "${DAT_TGN_TEST_USER_LIMIT}" \
  --out-dir "${OUT_DIR}"

"${PYTHON}" "${SCRIPT_DIR}/train_salom_dat_tgn.py" \
  --dataset-name orcid_val2013_h1_role_valtrain \
  "${common_train_args[@]}" \
  --early-stop-on-dat_tgn-m1 \
  --early-stop-eval-source validation \
  --early-stop-eval-time 43 \
  --test-user-limit "${DAT_TGN_VAL_USER_LIMIT}"

ROLE_BEST_EPOCH="$("${PYTHON}" - <<'PY'
import json, os
root = os.environ["SALOM_ROOT"]
p = os.path.join(root, "saved_models", "dat_tgn_salom", "orcid_val2013_h1_role_valtrain", "SALoM_seed0", "official_train_summary.json")
print(json.load(open(p, encoding="utf-8"))["best_epoch"])
PY
)"
echo "role best epoch: ${ROLE_BEST_EPOCH}"

"${PYTHON}" "${SCRIPT_DIR}/train_salom_dat_tgn.py" \
  --dataset-name orcid_val2013_h1_role \
  "${common_train_args[@]}" \
  --num-epochs "${ROLE_BEST_EPOCH}" \
  --eval-after-training \
  --eval-source test \
  --eval-user-limit "${DAT_TGN_TEST_USER_LIMIT}" \
  --out-dir "${OUT_DIR}"

echo "SALoM DAT_TGN val2013 official run finished. Results: ${OUT_DIR}"
