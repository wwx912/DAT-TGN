#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${DAT_TGN_PROJECT_ROOT:-/path/to/DAT-TGN}"
DATA_DIR="${DAT_TGN_DATA_DIR:-$PROJECT_ROOT/dataset/long_term_orcid_academic_all_val2013_canon_top20000_min5_role_v2_textconf_min5}"
EAGLE_DIR="${EAGLE_DIR:-$PROJECT_ROOT/external/EAGLE}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ ! -d "$EAGLE_DIR/link_prediction" ]; then
  echo "Missing EAGLE repo at $EAGLE_DIR"
  echo "Run: git clone https://github.com/TreeAI-Lab/EAGLE.git $EAGLE_DIR"
  exit 1
fi

cp "$SCRIPT_DIR/dat_tgn_eagle_fullrank.py" "$EAGLE_DIR/link_prediction/dat_tgn_eagle_fullrank.py"
cd "$EAGLE_DIR/link_prediction"

export DAT_TGN_VAL_USER_LIMIT="${DAT_TGN_VAL_USER_LIMIT:-50000}"

python dat_tgn_eagle_fullrank.py \
  --project-root "$PROJECT_ROOT" \
  --data-dir "$DATA_DIR" \
  --task both \
  --train-until 42 \
  --eval-source validation \
  --eval-time 43 \
  --test-user-limit "$DAT_TGN_VAL_USER_LIMIT" \
  --topk-list "${DAT_TGN_EAGLE_TOPK_LIST:-50,100}" \
  --alpha-list "${DAT_TGN_EAGLE_ALPHA_LIST:-0.5,0.9}" \
  --beta-list "${DAT_TGN_EAGLE_BETA_LIST:-0.5,0.8}" \
  --include-context-edges \
  --out-dir "$PROJECT_ROOT/eagle_dat_tgn_official/results/val2013" \
  --result-name "eagle_structure_validation_trainuntil42" \
  "$@"
