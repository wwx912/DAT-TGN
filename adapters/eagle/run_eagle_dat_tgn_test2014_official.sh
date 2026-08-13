#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${DAT_TGN_PROJECT_ROOT:-/path/to/DAT-TGN}"
DATA_DIR="${DAT_TGN_DATA_DIR:-$PROJECT_ROOT/dataset/long_term_orcid_academic_all_val2013_canon_top20000_min5_role_v2_textconf_min5}"
EAGLE_DIR="${EAGLE_DIR:-$PROJECT_ROOT/external/EAGLE}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BEST_JSONL="${DAT_TGN_EAGLE_BEST_JSONL:-$PROJECT_ROOT/eagle_dat_tgn_official/results/val2013/eagle_structure_validation_trainuntil42.jsonl}"

if [ ! -d "$EAGLE_DIR/link_prediction" ]; then
  echo "Missing EAGLE repo at $EAGLE_DIR"
  echo "Run: git clone https://github.com/TreeAI-Lab/EAGLE.git $EAGLE_DIR"
  exit 1
fi

if [ ! -f "$BEST_JSONL" ]; then
  echo "Missing validation result JSONL: $BEST_JSONL"
  echo "Run eagle_dat_tgn_official/run_eagle_dat_tgn_val2013_official.sh first."
  exit 1
fi

cp "$SCRIPT_DIR/dat_tgn_eagle_fullrank.py" "$EAGLE_DIR/link_prediction/dat_tgn_eagle_fullrank.py"
cd "$EAGLE_DIR/link_prediction"

export DAT_TGN_TEST_USER_LIMIT="${DAT_TGN_TEST_USER_LIMIT:-50000}"

python dat_tgn_eagle_fullrank.py \
  --project-root "$PROJECT_ROOT" \
  --data-dir "$DATA_DIR" \
  --task both \
  --train-until 43 \
  --eval-source test \
  --horizon 1 \
  --test-user-limit "$DAT_TGN_TEST_USER_LIMIT" \
  --best-from-jsonl "$BEST_JSONL" \
  --select-metric "${DAT_TGN_EAGLE_SELECT_METRIC:-mrr}" \
  --include-context-edges \
  --out-dir "$PROJECT_ROOT/eagle_dat_tgn_official/results/test2014" \
  --result-name "eagle_structure_test2014_trainuntil43" \
  "$@"
