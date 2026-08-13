# DAT_TGN-aligned L-STEP baseline

The recommended formal protocol now uses a 2013 validation year:

- validation selection: train on 1970-2012, validate on 2013
- final test: retrain on 1970-2013 for the selected epoch count, test on 2014
- use the first `DAT_TGN_TEST_USER_LIMIT=50000` evaluation users
- rank companies over 20,000 candidates and roles over 25 candidates
- report MRR, Acc@1, Acc@5, Acc@10

Run from the L-STEP repository root on AutoDL:

```bash
cd /path/to/L-STEP
export DAT_TGN_DATA_DIR=/path/to/processed_dataset
export DAT_TGN_TEST_USER_LIMIT=50000
export DAT_TGN_VAL_USER_LIMIT=50000
export DAT_TGN_LSTEP_MAX_EPOCHS=30
export DAT_TGN_EARLY_STOP_PATIENCE=6
export DAT_TGN_MIN_EPOCHS=3

bash run_lstep_dat_tgn_val2013_official.sh 2>&1 | tee lstep_dat_tgn_val2013_official.log
```

Output files:

- `dat_tgn_lstep_results_val2013/orcid_company_val2013_final_fullrank_metrics.csv`
- `dat_tgn_lstep_results_val2013/orcid_role_val2013_final_fullrank_metrics.csv`
- matching JSON files

The evaluator also prints a LaTeX row using percentage-point MRR, matching the
main paper table.
