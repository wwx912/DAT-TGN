#!/usr/bin/env bash
set -euo pipefail

export DAT_TGN_DATA_DIR="${DAT_TGN_DATA_DIR:-/path/to/processed_dataset}"
export DAT_TGN_TEST_USER_LIMIT="${DAT_TGN_TEST_USER_LIMIT:-50000}"
export DAT_TGN_EARLY_STOP_PATIENCE="${DAT_TGN_EARLY_STOP_PATIENCE:-6}"
export DAT_TGN_MIN_EPOCHS="${DAT_TGN_MIN_EPOCHS:-3}"
export DAT_TGN_LSTEP_MAX_EPOCHS="${DAT_TGN_LSTEP_MAX_EPOCHS:-30}"

python prepare_dat_tgn_lstep_official.py \
  --data-dir "$DAT_TGN_DATA_DIR" \
  --task both \
  --company-dataset-name orcid_company_dat_tgn \
  --role-dataset-name orcid_role_dat_tgn

python train_lstep_dat_tgn_no_val.py \
  --dataset_name orcid_company_dat_tgn \
  --model_name LSTEP \
  --seed 0 \
  --num_epochs "$DAT_TGN_LSTEP_MAX_EPOCHS" \
  --batch_size 512 \
  --num_neighbors 10 \
  --num_fft_batches 10 \
  --time_gap 5 \
  --early-stop-on-dat_tgn-m1 \
  --data-dir "$DAT_TGN_DATA_DIR" \
  --test-user-limit "$DAT_TGN_TEST_USER_LIMIT" \
  --early-stop-patience "$DAT_TGN_EARLY_STOP_PATIENCE" \
  --min-epochs "$DAT_TGN_MIN_EPOCHS" \
  --early-stop-metric mrr \
  --gpu 0

python evaluate_lstep_dat_tgn_fullrank.py \
  --data-dir "$DAT_TGN_DATA_DIR" \
  --dataset_name orcid_company_dat_tgn \
  --model_name LSTEP \
  --seed 0 \
  --gpu 0 \
  --test-user-limit "$DAT_TGN_TEST_USER_LIMIT" \
  --horizons 1

python train_lstep_dat_tgn_no_val.py \
  --dataset_name orcid_role_dat_tgn \
  --model_name LSTEP \
  --seed 0 \
  --num_epochs "$DAT_TGN_LSTEP_MAX_EPOCHS" \
  --batch_size 512 \
  --num_neighbors 10 \
  --num_fft_batches 10 \
  --time_gap 5 \
  --early-stop-on-dat_tgn-m1 \
  --data-dir "$DAT_TGN_DATA_DIR" \
  --test-user-limit "$DAT_TGN_TEST_USER_LIMIT" \
  --early-stop-patience "$DAT_TGN_EARLY_STOP_PATIENCE" \
  --min-epochs "$DAT_TGN_MIN_EPOCHS" \
  --early-stop-metric mrr \
  --gpu 0

python evaluate_lstep_dat_tgn_fullrank.py \
  --data-dir "$DAT_TGN_DATA_DIR" \
  --dataset_name orcid_role_dat_tgn \
  --model_name LSTEP \
  --seed 0 \
  --gpu 0 \
  --test-user-limit "$DAT_TGN_TEST_USER_LIMIT" \
  --horizons 1
