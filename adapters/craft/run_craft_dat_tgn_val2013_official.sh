#!/usr/bin/env bash
set -euo pipefail

DAT_TGN_DATA_DIR="${DAT_TGN_DATA_DIR:-/path/to/processed_dataset}"
DAT_TGN_TEST_USER_LIMIT="${DAT_TGN_TEST_USER_LIMIT:-50000}"
DAT_TGN_VAL_USER_LIMIT="${DAT_TGN_VAL_USER_LIMIT:-50000}"
DAT_TGN_CRAFT_MAX_EPOCHS="${DAT_TGN_CRAFT_MAX_EPOCHS:-30}"
DAT_TGN_EARLY_STOP_PATIENCE="${DAT_TGN_EARLY_STOP_PATIENCE:-6}"
DAT_TGN_MIN_EPOCHS="${DAT_TGN_MIN_EPOCHS:-3}"
DAT_TGN_GPU="${DAT_TGN_GPU:-0}"
DAT_TGN_CRAFT_BATCH_SIZE="${DAT_TGN_CRAFT_BATCH_SIZE:-512}"
DAT_TGN_CRAFT_NUM_NEIGHBORS="${DAT_TGN_CRAFT_NUM_NEIGHBORS:-30}"
DAT_TGN_CRAFT_EMBEDDING_SIZE="${DAT_TGN_CRAFT_EMBEDDING_SIZE:-64}"
DAT_TGN_CRAFT_EVAL_USER_BATCH_SIZE="${DAT_TGN_CRAFT_EVAL_USER_BATCH_SIZE:-8}"
DAT_TGN_CRAFT_EVAL_CANDIDATE_BATCH_SIZE="${DAT_TGN_CRAFT_EVAL_CANDIDATE_BATCH_SIZE:-2048}"
OUT_DIR="${OUT_DIR:-dat_tgn_craft_results_val2013}"

export DAT_TGN_DATA_DIR DAT_TGN_TEST_USER_LIMIT DAT_TGN_VAL_USER_LIMIT
export DAT_TGN_EARLY_STOP_PATIENCE DAT_TGN_MIN_EPOCHS

python prepare_dat_tgn_craft_official.py \
  --data-dir "$DAT_TGN_DATA_DIR" \
  --task both \
  --company-dataset-name orcid_company_craft_val2013_train \
  --role-dataset-name orcid_role_craft_val2013_train \
  --train-until 42

python prepare_dat_tgn_craft_official.py \
  --data-dir "$DAT_TGN_DATA_DIR" \
  --task both \
  --company-dataset-name orcid_company_craft_val2013_final \
  --role-dataset-name orcid_role_craft_val2013_final \
  --train-until 43

common_train_args=(
  --gpu "$DAT_TGN_GPU"
  --num_epochs "$DAT_TGN_CRAFT_MAX_EPOCHS"
  --batch_size "$DAT_TGN_CRAFT_BATCH_SIZE"
  --num_neighbors "$DAT_TGN_CRAFT_NUM_NEIGHBORS"
  --embedding_size "$DAT_TGN_CRAFT_EMBEDDING_SIZE"
  --num_layers 2
  --loss BPR
  --hidden_dropout 0.1
  --attn_dropout_prob 0.1
  --emb_dropout_prob 0.1
  --output_cat_time_intervals
  --output_cat_repeat_times
  --use_pos
  --eval-user-batch-size "$DAT_TGN_CRAFT_EVAL_USER_BATCH_SIZE"
  --eval-candidate-batch-size "$DAT_TGN_CRAFT_EVAL_CANDIDATE_BATCH_SIZE"
)

python train_craft_dat_tgn.py \
  --dataset_name orcid_company_craft_val2013_train \
  "${common_train_args[@]}" \
  --early-stop-on-dat_tgn-m1 \
  --early-stop-eval-source validation \
  --early-stop-eval-time 43 \
  --test-user-limit "$DAT_TGN_VAL_USER_LIMIT"

COMPANY_BEST_EPOCH="$(python - <<'PY'
import json
p = "saved_models/dat_tgn_craft/orcid_company_craft_val2013_train/CRAFT_seed0/official_train_summary.json"
print(json.load(open(p, encoding="utf-8"))["best_epoch"])
PY
)"
echo "company best epoch: ${COMPANY_BEST_EPOCH}"

python train_craft_dat_tgn.py \
  --dataset_name orcid_company_craft_val2013_final \
  "${common_train_args[@]}" \
  --num_epochs "$COMPANY_BEST_EPOCH"

python evaluate_craft_dat_tgn_fullrank.py \
  --dataset_name orcid_company_craft_val2013_final \
  --data-dir "$DAT_TGN_DATA_DIR" \
  --eval-source test \
  --horizon 1 \
  --test-user-limit "$DAT_TGN_TEST_USER_LIMIT" \
  --gpu "$DAT_TGN_GPU" \
  --num_neighbors "$DAT_TGN_CRAFT_NUM_NEIGHBORS" \
  --user-batch-size "$DAT_TGN_CRAFT_EVAL_USER_BATCH_SIZE" \
  --candidate-batch-size "$DAT_TGN_CRAFT_EVAL_CANDIDATE_BATCH_SIZE" \
  --out-dir "$OUT_DIR"

python train_craft_dat_tgn.py \
  --dataset_name orcid_role_craft_val2013_train \
  "${common_train_args[@]}" \
  --early-stop-on-dat_tgn-m1 \
  --early-stop-eval-source validation \
  --early-stop-eval-time 43 \
  --test-user-limit "$DAT_TGN_VAL_USER_LIMIT"

ROLE_BEST_EPOCH="$(python - <<'PY'
import json
p = "saved_models/dat_tgn_craft/orcid_role_craft_val2013_train/CRAFT_seed0/official_train_summary.json"
print(json.load(open(p, encoding="utf-8"))["best_epoch"])
PY
)"
echo "role best epoch: ${ROLE_BEST_EPOCH}"

python train_craft_dat_tgn.py \
  --dataset_name orcid_role_craft_val2013_final \
  "${common_train_args[@]}" \
  --num_epochs "$ROLE_BEST_EPOCH"

python evaluate_craft_dat_tgn_fullrank.py \
  --dataset_name orcid_role_craft_val2013_final \
  --data-dir "$DAT_TGN_DATA_DIR" \
  --eval-source test \
  --horizon 1 \
  --test-user-limit "$DAT_TGN_TEST_USER_LIMIT" \
  --gpu "$DAT_TGN_GPU" \
  --num_neighbors "$DAT_TGN_CRAFT_NUM_NEIGHBORS" \
  --user-batch-size "$DAT_TGN_CRAFT_EVAL_USER_BATCH_SIZE" \
  --candidate-batch-size "$DAT_TGN_CRAFT_EVAL_CANDIDATE_BATCH_SIZE" \
  --out-dir "$OUT_DIR"

echo "CRAFT DAT_TGN val2013 official run finished. Results: ${OUT_DIR}"
