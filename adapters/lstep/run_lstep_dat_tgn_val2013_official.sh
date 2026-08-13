#!/usr/bin/env bash
set -euo pipefail

export DAT_TGN_DATA_DIR="${DAT_TGN_DATA_DIR:-/path/to/processed_dataset}"
export DAT_TGN_TEST_USER_LIMIT="${DAT_TGN_TEST_USER_LIMIT:-50000}"
export DAT_TGN_VAL_USER_LIMIT="${DAT_TGN_VAL_USER_LIMIT:-$DAT_TGN_TEST_USER_LIMIT}"
export DAT_TGN_EARLY_STOP_PATIENCE="${DAT_TGN_EARLY_STOP_PATIENCE:-6}"
export DAT_TGN_MIN_EPOCHS="${DAT_TGN_MIN_EPOCHS:-3}"
export DAT_TGN_LSTEP_MAX_EPOCHS="${DAT_TGN_LSTEP_MAX_EPOCHS:-30}"

COMMON_TRAIN_ARGS=(
  --model_name LSTEP
  --seed 0
  --batch_size 512
  --num_neighbors 10
  --num_fft_batches 10
  --time_gap 5
  --gpu 0
)

echo "Prepare L-STEP data: validation train <= 2012, final train <= 2013"
python prepare_dat_tgn_lstep_official.py \
  --data-dir "$DAT_TGN_DATA_DIR" \
  --task both \
  --train-until 42 \
  --company-dataset-name orcid_company_val2013_train \
  --role-dataset-name orcid_role_val2013_train

python prepare_dat_tgn_lstep_official.py \
  --data-dir "$DAT_TGN_DATA_DIR" \
  --task both \
  --train-until 43 \
  --company-dataset-name orcid_company_val2013_final \
  --role-dataset-name orcid_role_val2013_final

echo "Select company best epoch on validation year 2013"
python train_lstep_dat_tgn_no_val.py \
  --dataset_name orcid_company_val2013_train \
  --num_epochs "$DAT_TGN_LSTEP_MAX_EPOCHS" \
  "${COMMON_TRAIN_ARGS[@]}" \
  --early-stop-on-dat_tgn-m1 \
  --early-stop-eval-source validation \
  --early-stop-eval-time 43 \
  --early-stop-horizon 1 \
  --data-dir "$DAT_TGN_DATA_DIR" \
  --test-user-limit "$DAT_TGN_VAL_USER_LIMIT" \
  --early-stop-patience "$DAT_TGN_EARLY_STOP_PATIENCE" \
  --min-epochs "$DAT_TGN_MIN_EPOCHS" \
  --early-stop-metric mrr

COMPANY_BEST_EPOCH="$(python - <<'PY'
import json
path = "saved_models/LSTEPnode_edge_feat/orcid_company_val2013_train/LSTEPnode_edge_feat_seed0/official_train_config.json"
with open(path, encoding="utf-8") as f:
    cfg = json.load(f)
print(int(cfg.get("best_epoch") or cfg.get("saved_epoch") or 1))
PY
)"
echo "Company best epoch from 2013 validation: ${COMPANY_BEST_EPOCH}"

echo "Retrain company on <= 2013 for best epoch, then test 2014"
python train_lstep_dat_tgn_no_val.py \
  --dataset_name orcid_company_val2013_final \
  --num_epochs "$COMPANY_BEST_EPOCH" \
  "${COMMON_TRAIN_ARGS[@]}"

python evaluate_lstep_dat_tgn_fullrank.py \
  --data-dir "$DAT_TGN_DATA_DIR" \
  --dataset_name orcid_company_val2013_final \
  --model_name LSTEP \
  --seed 0 \
  --gpu 0 \
  --test-user-limit "$DAT_TGN_TEST_USER_LIMIT" \
  --eval-source test \
  --horizons 1 \
  --out-dir dat_tgn_lstep_results_val2013

echo "Select role best epoch on validation year 2013"
python train_lstep_dat_tgn_no_val.py \
  --dataset_name orcid_role_val2013_train \
  --num_epochs "$DAT_TGN_LSTEP_MAX_EPOCHS" \
  "${COMMON_TRAIN_ARGS[@]}" \
  --early-stop-on-dat_tgn-m1 \
  --early-stop-eval-source validation \
  --early-stop-eval-time 43 \
  --early-stop-horizon 1 \
  --data-dir "$DAT_TGN_DATA_DIR" \
  --test-user-limit "$DAT_TGN_VAL_USER_LIMIT" \
  --early-stop-patience "$DAT_TGN_EARLY_STOP_PATIENCE" \
  --min-epochs "$DAT_TGN_MIN_EPOCHS" \
  --early-stop-metric mrr

ROLE_BEST_EPOCH="$(python - <<'PY'
import json
path = "saved_models/LSTEPnode_edge_feat/orcid_role_val2013_train/LSTEPnode_edge_feat_seed0/official_train_config.json"
with open(path, encoding="utf-8") as f:
    cfg = json.load(f)
print(int(cfg.get("best_epoch") or cfg.get("saved_epoch") or 1))
PY
)"
echo "Role best epoch from 2013 validation: ${ROLE_BEST_EPOCH}"

echo "Retrain role on <= 2013 for best epoch, then test 2014"
python train_lstep_dat_tgn_no_val.py \
  --dataset_name orcid_role_val2013_final \
  --num_epochs "$ROLE_BEST_EPOCH" \
  "${COMMON_TRAIN_ARGS[@]}"

python evaluate_lstep_dat_tgn_fullrank.py \
  --data-dir "$DAT_TGN_DATA_DIR" \
  --dataset_name orcid_role_val2013_final \
  --model_name LSTEP \
  --seed 0 \
  --gpu 0 \
  --test-user-limit "$DAT_TGN_TEST_USER_LIMIT" \
  --eval-source test \
  --horizons 1 \
  --out-dir dat_tgn_lstep_results_val2013

echo "Done. Results are in dat_tgn_lstep_results_val2013/"
