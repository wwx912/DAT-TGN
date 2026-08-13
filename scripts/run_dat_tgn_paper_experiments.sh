#!/usr/bin/env bash
set -euo pipefail

# Paper experiments for DAT-TGN.
#
# Usage examples:
#   DATASET=orcid MODE=hyper bash run_dat_tgn_paper_experiments.sh
#   DATASET=cadre MODE=hyper bash run_dat_tgn_paper_experiments.sh
#   DATASET=orcid MODE=ablation DAT_TGN_EMB_DIM=128 DAT_TGN_TRIPLE_NEG=5 DAT_TGN_TRIPLE_WEIGHT=0.1 bash run_dat_tgn_paper_experiments.sh
#   DATASET=cadre MODE=all bash run_dat_tgn_paper_experiments.sh
#
# Protocol:
#   hyper     : validation split only.
#   ablation  : validation split selects best epoch, then final test split is
#               trained for that fixed number of epochs.
#   test      : final test split with the current selected hyperparameters.
#   all       : hyper + ablation + test.

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DATASET="${DATASET:-${1:-orcid}}"
MODE="${MODE:-hyper}"
BASE_OUT="${DAT_TGN_PAPER_RESULT_ROOT:-$REPO_DIR/paper_experiments_dat_tgn}"
BEST_METRIC="${DAT_TGN_BEST_METRIC:-avg_mrr}"

ORCID_CSV_DIR="${ORCID_ACADEMIC_CSV_DIR:-$REPO_DIR/dataset/orcid_academic_xml_0_9}"
ORCID_VAL_DATA_DIR="${ORCID_VAL_DATA_DIR:-$REPO_DIR/dataset/long_term_orcid_academic_all_val2012_canon_top20000_min5_role_v2_textconf_min5}"
ORCID_TEST_DATA_DIR="${ORCID_TEST_DATA_DIR:-$REPO_DIR/dataset/long_term_orcid_academic_all_val2013_canon_top20000_min5_role_v2_textconf_min5}"

CADRE_VAL_DATA_DIR="${CADRE_VAL_DATA_DIR:-$REPO_DIR/dataset/long_term_cadre_val2014}"
CADRE_TEST_DATA_DIR="${CADRE_TEST_DATA_DIR:-$REPO_DIR/dataset/long_term_cadre}"

case "$DATASET" in
  orcid)
    VAL_DATA_DIR="$ORCID_VAL_DATA_DIR"
    TEST_DATA_DIR="$ORCID_TEST_DATA_DIR"
    TEST_USER_LIMIT_DEFAULT=50000
    TRAIN_BATCH_DEFAULT=256
    TEST_BATCH_DEFAULT=128
    MAX_LEN_DEFAULT=30
    ;;
  cadre|school)
    DATASET="cadre"
    VAL_DATA_DIR="$CADRE_VAL_DATA_DIR"
    TEST_DATA_DIR="$CADRE_TEST_DATA_DIR"
    TEST_USER_LIMIT_DEFAULT=0
    TRAIN_BATCH_DEFAULT=128
    TEST_BATCH_DEFAULT=128
    MAX_LEN_DEFAULT=30
    ;;
  *)
    echo "ERROR: DATASET must be orcid or cadre, got: $DATASET" >&2
    exit 1
    ;;
esac

ensure_orcid_validation_dataset() {
  if [[ -f "$VAL_DATA_DIR/train_data.pickle" ]]; then
    return
  fi
  if [[ ! -d "$ORCID_CSV_DIR" ]]; then
    echo "ERROR: ORCID validation dataset missing: $VAL_DATA_DIR" >&2
    echo "       ORCID CSV directory is also missing: $ORCID_CSV_DIR" >&2
    echo "       Please upload/build the val2012 dataset, or set ORCID_VAL_DATA_DIR." >&2
    exit 1
  fi
  echo "Building ORCID validation dataset: $VAL_DATA_DIR"
  "$PYTHON_BIN" "$REPO_DIR/data/build_orcid_academic_dataset.py" \
    --skip-parse \
    --csv-dir "$ORCID_CSV_DIR" \
    --out-dir "$VAL_DATA_DIR" \
    --train-split-year 2012 \
    --min-careers 5 \
    --max-careers 50 \
    --job-mode role \
    --company-vocab all \
    --company-min-freq 5 \
    --company-topk 20000 \
    --company-entity-resolution id_alias \
    --company-alias-scope train \
    --company-alias-min-count 1 \
    --company-name-fallback country \
    --job-text-dim 256
}

ensure_cadre_validation_dataset() {
  if [[ -f "$VAL_DATA_DIR/train_data.pickle" ]]; then
    return
  fi
  echo "Building cadre/school validation dataset: $VAL_DATA_DIR"
  "$PYTHON_BIN" "$REPO_DIR/data/build_cadre_career_dataset.py" \
    --processed-out-dir "$VAL_DATA_DIR" \
    --train-split-year 2013
}

ensure_datasets() {
  if [[ "$DATASET" == "orcid" ]]; then
    ensure_orcid_validation_dataset
  else
    ensure_cadre_validation_dataset
  fi
  if [[ ! -f "$TEST_DATA_DIR/train_data.pickle" ]]; then
    echo "ERROR: final test dataset missing: $TEST_DATA_DIR" >&2
    exit 1
  fi
}

set_common_env() {
  export DAT_TGN_USE_TGN=1
  export DAT_TGN_TGN_ENGINE=master
  export DAT_TGN_DEVICE="${DAT_TGN_DEVICE:-cuda:0}"
  export DAT_TGN_HORIZON=1
  export DAT_TGN_TRAIN_USER_LIMIT="${DAT_TGN_TRAIN_USER_LIMIT:-0}"
  export DAT_TGN_TEST_USER_LIMIT="${DAT_TGN_TEST_USER_LIMIT:-$TEST_USER_LIMIT_DEFAULT}"
  export DAT_TGN_TRAIN_BATCH="${DAT_TGN_TRAIN_BATCH:-$TRAIN_BATCH_DEFAULT}"
  export DAT_TGN_TEST_BATCH="${DAT_TGN_TEST_BATCH:-$TEST_BATCH_DEFAULT}"
  export DAT_TGN_MAX_LEN="${DAT_TGN_MAX_LEN:-$MAX_LEN_DEFAULT}"

  export DAT_TGN_EPOCHS="${DAT_TGN_EPOCHS:-30}"
  export DAT_TGN_EARLY_STOP_PATIENCE="${DAT_TGN_EARLY_STOP_PATIENCE:-6}"
  export DAT_TGN_MIN_EPOCHS="${DAT_TGN_MIN_EPOCHS:-3}"
  export DAT_TGN_EVAL_BEFORE_TRAIN="${DAT_TGN_EVAL_BEFORE_TRAIN:-1}"
  export DAT_TGN_BEST_METRIC="$BEST_METRIC"

  export DAT_TGN_LR="${DAT_TGN_LR:-0.0003}"
  export DAT_TGN_DROPOUT="${DAT_TGN_DROPOUT:-0.1}"
  export DAT_TGN_EMB_DIM="${DAT_TGN_EMB_DIM:-128}"
  export DAT_TGN_ATTENTION_HEADS="${DAT_TGN_ATTENTION_HEADS:-4}"
  export DAT_TGN_TRIPLE_NEG="${DAT_TGN_TRIPLE_NEG:-5}"
  export DAT_TGN_TRIPLE_WEIGHT="${DAT_TGN_TRIPLE_WEIGHT:-0.1}"
  export DAT_TGN_CONTRAST_TAU="${DAT_TGN_CONTRAST_TAU:-0.2}"

  export DAT_TGN_HORIZON_AWARE_TRAIN="${DAT_TGN_HORIZON_AWARE_TRAIN:-1}"
  export DAT_TGN_MULTI_LABEL_TRAIN="${DAT_TGN_MULTI_LABEL_TRAIN:-1}"
  export DAT_TGN_GLOBAL_MEMORY_TRAIN="${DAT_TGN_GLOBAL_MEMORY_TRAIN:-1}"
  export DAT_TGN_GLOBAL_MEMORY_EVAL="${DAT_TGN_GLOBAL_MEMORY_EVAL:-1}"

  export DAT_TGN_EXPAND_DURATION="${DAT_TGN_EXPAND_DURATION:-1}"
  export DAT_TGN_USE_DURATION_TIME="${DAT_TGN_USE_DURATION_TIME:-1}"
  export DAT_TGN_USE_TEMPORAL_ATTENTION="${DAT_TGN_USE_TEMPORAL_ATTENTION:-1}"
  export DAT_TGN_USE_TERNARY_FUSION="${DAT_TGN_USE_TERNARY_FUSION:-1}"

  export DAT_TGN_USE_FREQ_PRIOR="${DAT_TGN_USE_FREQ_PRIOR:-1}"
  export DAT_TGN_USE_STRUCTURED_PRIORS="${DAT_TGN_USE_STRUCTURED_PRIORS:-1}"
  export DAT_TGN_USE_GRAPH_ATTENTION="${DAT_TGN_USE_GRAPH_ATTENTION:-1}"
  export DAT_TGN_USE_JOB_TRANSITION="${DAT_TGN_USE_JOB_TRANSITION:-1}"

  export DAT_TGN_FIELD_AUX_WEIGHT="${DAT_TGN_FIELD_AUX_WEIGHT:-0}"
  export DAT_TGN_STAGE_AUX_WEIGHT="${DAT_TGN_STAGE_AUX_WEIGHT:-0}"
  export DAT_TGN_USER_WEIGHT="${DAT_TGN_USER_WEIGHT:-0}"
  export DAT_TGN_COMP_WEIGHT="${DAT_TGN_COMP_WEIGHT:-1.0}"
  export DAT_TGN_JOB_WEIGHT="${DAT_TGN_JOB_WEIGHT:-3.0}"
  export DAT_TGN_COMP_MARGIN_WEIGHT="${DAT_TGN_COMP_MARGIN_WEIGHT:-0}"
  export DAT_TGN_JOB_MARGIN_WEIGHT="${DAT_TGN_JOB_MARGIN_WEIGHT:-0}"
  export DAT_TGN_MARGIN_NEG="${DAT_TGN_MARGIN_NEG:-0}"

  export DAT_TGN_AMP="${DAT_TGN_AMP:-1}"
  export DAT_TGN_AMP_DTYPE="${DAT_TGN_AMP_DTYPE:-float16}"
  export DAT_TGN_MATMUL_PRECISION="${DAT_TGN_MATMUL_PRECISION:-high}"
  export DAT_TGN_CUDNN_BENCHMARK="${DAT_TGN_CUDNN_BENCHMARK:-1}"
  export DAT_TGN_PIN_MEMORY="${DAT_TGN_PIN_MEMORY:-1}"
  export DAT_TGN_DATALOADER_WORKERS="${DAT_TGN_DATALOADER_WORKERS:-0}"
}

run_one() {
  local data_dir="$1"
  local out_dir="$2"
  shift 2
  (
    set_common_env
    export DAT_TGN_DATA_DIR="$data_dir"
    export DAT_TGN_RESULT_DIR="$out_dir"
    for override in "$@"; do
      export "$override"
    done
    mkdir -p "$out_dir"
    env | sort | grep '^DAT_TGN_' > "$out_dir/env.txt"
    echo "===== RUN $DATASET: $out_dir ====="
    echo "data_dir=$DAT_TGN_DATA_DIR"
    echo "metric=$DAT_TGN_BEST_METRIC epochs=$DAT_TGN_EPOCHS patience=$DAT_TGN_EARLY_STOP_PATIENCE"
    cd "$REPO_DIR"
    "$PYTHON_BIN" -u train.py
  ) 2>&1 | tee "$out_dir/run.log"
}

best_epoch_from_metrics() {
  local metrics_path="$1"
  local metric="$2"
  "$PYTHON_BIN" - "$metrics_path" "$metric" <<'PY'
import csv
import sys
from pathlib import Path

path = Path(sys.argv[1])
metric = sys.argv[2]
rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
if not rows:
    raise SystemExit(f"no rows in {path}")
if metric not in rows[0]:
    metric = "avg_mrr" if "avg_mrr" in rows[0] else list(rows[0].keys())[1]
best = max(rows, key=lambda r: float(r.get(metric, 0.0) or 0.0))
print(int(float(best["epoch"])) + 1)
PY
}

run_hyper() {
  local root="$BASE_OUT/$DATASET/hyper_val"
  run_one "$VAL_DATA_DIR" "$root/base"
  for value in 64 128 256; do
    run_one "$VAL_DATA_DIR" "$root/emb_dim_$value" "DAT_TGN_EMB_DIM=$value"
  done
  for value in 1 5 10; do
    run_one "$VAL_DATA_DIR" "$root/triple_neg_$value" "DAT_TGN_TRIPLE_NEG=$value"
  done
  for value in 0.05 0.1 0.2; do
    run_one "$VAL_DATA_DIR" "$root/lambda_triple_$value" "DAT_TGN_TRIPLE_WEIGHT=$value"
  done
  for value in 0.1 0.2 0.5; do
    run_one "$VAL_DATA_DIR" "$root/contrast_tau_$value" "DAT_TGN_CONTRAST_TAU=$value"
  done
}

run_fixed_test() {
  local tag="$1"
  shift
  local val_out="$BASE_OUT/$DATASET/select_epoch/$tag"
  run_one "$VAL_DATA_DIR" "$val_out" "$@"
  local fixed_epochs
  fixed_epochs="$(best_epoch_from_metrics "$val_out/metrics.csv" "$BEST_METRIC")"
  local test_out="$BASE_OUT/$DATASET/test_fixed_epoch/${tag}_epochs${fixed_epochs}"
  run_one "$TEST_DATA_DIR" "$test_out" \
    "DAT_TGN_EPOCHS=$fixed_epochs" \
    "DAT_TGN_EARLY_STOP_PATIENCE=0" \
    "DAT_TGN_MIN_EPOCHS=0" \
    "DAT_TGN_EVAL_BEFORE_TRAIN=0" \
    "$@"
}

run_ablation() {
  run_fixed_test "full"
  run_fixed_test "no_duration_time" "DAT_TGN_USE_DURATION_TIME=0"
  run_fixed_test "no_temporal_attention" "DAT_TGN_USE_TEMPORAL_ATTENTION=0"
  run_fixed_test "no_graph_neighbor_attention" "DAT_TGN_USE_GRAPH_ATTENTION=0"
  run_fixed_test "no_structured_priors" "DAT_TGN_USE_STRUCTURED_PRIORS=0"
  run_fixed_test "no_job_transition" "DAT_TGN_USE_JOB_TRANSITION=0"
  run_fixed_test "no_triple_contrast" "DAT_TGN_TRIPLE_WEIGHT=0"
  run_fixed_test "no_ternary_fusion" "DAT_TGN_USE_TERNARY_FUSION=0" "DAT_TGN_TRIPLE_WEIGHT=0"
}

run_test() {
  run_fixed_test "selected_hyperparams"
}

ensure_datasets

case "$MODE" in
  hyper)
    run_hyper
    ;;
  ablation)
    run_ablation
    ;;
  test)
    run_test
    ;;
  all)
    run_hyper
    run_ablation
    run_test
    ;;
  *)
    echo "ERROR: MODE must be hyper, ablation, test, or all; got: $MODE" >&2
    exit 1
    ;;
esac

"$PYTHON_BIN" "$REPO_DIR/scripts/summarize_experiments.py" \
  --root "$BASE_OUT/$DATASET" \
  --out "$BASE_OUT/$DATASET/summary.csv"
echo "Summary saved to $BASE_OUT/$DATASET/summary.csv"
