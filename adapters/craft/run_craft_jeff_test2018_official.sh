#!/usr/bin/env bash
set -euo pipefail

CRAFT_ROOT="${CRAFT_ROOT:-$(pwd)}"
JEFF_VAL_DATA_DIR="${JEFF_VAL_DATA_DIR:-/path/to/jeff_resume_val2017}"
JEFF_TEST_DATA_DIR="${JEFF_TEST_DATA_DIR:-/path/to/jeff_resume_test2018}"
DAT_TGN_VAL_USER_LIMIT="${DAT_TGN_VAL_USER_LIMIT:-50000}"
DAT_TGN_TEST_USER_LIMIT="${DAT_TGN_TEST_USER_LIMIT:-50000}"
DAT_TGN_CRAFT_MAX_EPOCHS="${DAT_TGN_CRAFT_MAX_EPOCHS:-30}"
DAT_TGN_EARLY_STOP_PATIENCE="${DAT_TGN_EARLY_STOP_PATIENCE:-6}"
DAT_TGN_MIN_EPOCHS="${DAT_TGN_MIN_EPOCHS:-3}"
DAT_TGN_GPU="${DAT_TGN_GPU:-0}"
DAT_TGN_CRAFT_BATCH_SIZE="${DAT_TGN_CRAFT_BATCH_SIZE:-128}"
DAT_TGN_CRAFT_NUM_NEIGHBORS="${DAT_TGN_CRAFT_NUM_NEIGHBORS:-30}"
DAT_TGN_CRAFT_EMBEDDING_SIZE="${DAT_TGN_CRAFT_EMBEDDING_SIZE:-64}"
DAT_TGN_CRAFT_EVAL_USER_BATCH_SIZE="${DAT_TGN_CRAFT_EVAL_USER_BATCH_SIZE:-8}"
DAT_TGN_CRAFT_EVAL_CANDIDATE_BATCH_SIZE="${DAT_TGN_CRAFT_EVAL_CANDIDATE_BATCH_SIZE:-2048}"
OUT_DIR="${OUT_DIR:-dat_tgn_craft_results_jeff_test2018}"

cd "$CRAFT_ROOT"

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
  --no-amp
  --eval-user-batch-size "$DAT_TGN_CRAFT_EVAL_USER_BATCH_SIZE"
  --eval-candidate-batch-size "$DAT_TGN_CRAFT_EVAL_CANDIDATE_BATCH_SIZE"
)

echo "Preparing Jeff CRAFT validation-selection graphs..."
python prepare_dat_tgn_craft_official.py \
  --data-dir "$JEFF_VAL_DATA_DIR" \
  --task both \
  --company-dataset-name jeff_company_craft_val2017_train \
  --role-dataset-name jeff_role_craft_val2017_train \
  --train-until 32

echo "Preparing Jeff CRAFT final-test graphs..."
python prepare_dat_tgn_craft_official.py \
  --data-dir "$JEFF_TEST_DATA_DIR" \
  --task both \
  --company-dataset-name jeff_company_craft_test2018_final \
  --role-dataset-name jeff_role_craft_test2018_final \
  --train-until 33

echo "Training Jeff company validation model..."
python train_craft_dat_tgn.py \
  --dataset_name jeff_company_craft_val2017_train \
  --data-dir "$JEFF_VAL_DATA_DIR" \
  "${common_train_args[@]}" \
  --early-stop-on-dat_tgn-m1 \
  --early-stop-eval-source validation \
  --early-stop-eval-time 33 \
  --test-user-limit "$DAT_TGN_VAL_USER_LIMIT" \
  --no-filter-company-history-candidates

COMPANY_BEST_EPOCH="$(python - <<'PY'
import json
p = "saved_models/dat_tgn_craft/jeff_company_craft_val2017_train/CRAFT_seed0/official_train_summary.json"
print(json.load(open(p, encoding="utf-8"))["best_epoch"])
PY
)"
echo "company best epoch: ${COMPANY_BEST_EPOCH}"

echo "Training Jeff company final model..."
python train_craft_dat_tgn.py \
  --dataset_name jeff_company_craft_test2018_final \
  --data-dir "$JEFF_TEST_DATA_DIR" \
  "${common_train_args[@]}" \
  --num_epochs "$COMPANY_BEST_EPOCH" \
  --no-filter-company-history-candidates

echo "Evaluating Jeff company final model..."
python evaluate_craft_dat_tgn_fullrank.py \
  --dataset_name jeff_company_craft_test2018_final \
  --data-dir "$JEFF_TEST_DATA_DIR" \
  --eval-source test \
  --horizon 1 \
  --test-user-limit "$DAT_TGN_TEST_USER_LIMIT" \
  --gpu "$DAT_TGN_GPU" \
  --num_neighbors "$DAT_TGN_CRAFT_NUM_NEIGHBORS" \
  --user-batch-size "$DAT_TGN_CRAFT_EVAL_USER_BATCH_SIZE" \
  --candidate-batch-size "$DAT_TGN_CRAFT_EVAL_CANDIDATE_BATCH_SIZE" \
  --no-amp \
  --no-filter-company-history-candidates \
  --out-dir "$OUT_DIR"

echo "Training Jeff role validation model..."
python train_craft_dat_tgn.py \
  --dataset_name jeff_role_craft_val2017_train \
  --data-dir "$JEFF_VAL_DATA_DIR" \
  "${common_train_args[@]}" \
  --early-stop-on-dat_tgn-m1 \
  --early-stop-eval-source validation \
  --early-stop-eval-time 33 \
  --test-user-limit "$DAT_TGN_VAL_USER_LIMIT"

ROLE_BEST_EPOCH="$(python - <<'PY'
import json
p = "saved_models/dat_tgn_craft/jeff_role_craft_val2017_train/CRAFT_seed0/official_train_summary.json"
print(json.load(open(p, encoding="utf-8"))["best_epoch"])
PY
)"
echo "role best epoch: ${ROLE_BEST_EPOCH}"

echo "Training Jeff role final model..."
python train_craft_dat_tgn.py \
  --dataset_name jeff_role_craft_test2018_final \
  --data-dir "$JEFF_TEST_DATA_DIR" \
  "${common_train_args[@]}" \
  --num_epochs "$ROLE_BEST_EPOCH"

echo "Evaluating Jeff role final model..."
python evaluate_craft_dat_tgn_fullrank.py \
  --dataset_name jeff_role_craft_test2018_final \
  --data-dir "$JEFF_TEST_DATA_DIR" \
  --eval-source test \
  --horizon 1 \
  --test-user-limit "$DAT_TGN_TEST_USER_LIMIT" \
  --gpu "$DAT_TGN_GPU" \
  --num_neighbors "$DAT_TGN_CRAFT_NUM_NEIGHBORS" \
  --user-batch-size "$DAT_TGN_CRAFT_EVAL_USER_BATCH_SIZE" \
  --candidate-batch-size "$DAT_TGN_CRAFT_EVAL_CANDIDATE_BATCH_SIZE" \
  --no-amp \
  --out-dir "$OUT_DIR"

echo "CRAFT Jeff test2018 run finished. Results: ${OUT_DIR}"
