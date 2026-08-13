# CRAFT DAT_TGN Baseline

Copy these files into the CRAFT repository root:

`/path/to/CRAFT`

The official DAT_TGN-aligned protocol is:

- validation selection: train histories <= 2012, validation labels = 2013
- final test: train histories <= 2013, test labels = 2014
- M = 1 only
- company full rank over 20,000 companies
- role full rank over 25 jobs
- metrics: MRR, Acc@1, Acc@5, Acc@10

Run:

```bash
cd /path/to/CRAFT

export DAT_TGN_DATA_DIR=/path/to/processed_dataset
export DAT_TGN_TEST_USER_LIMIT=50000
export DAT_TGN_VAL_USER_LIMIT=50000
export DAT_TGN_CRAFT_MAX_EPOCHS=30
export DAT_TGN_EARLY_STOP_PATIENCE=6
export DAT_TGN_MIN_EPOCHS=3

bash run_craft_dat_tgn_val2013_official.sh 2>&1 | tee craft_dat_tgn_val2013_official.log
```

Final files are written to:

`dat_tgn_craft_results_val2013/`

Expected result files:

- `orcid_company_craft_val2013_final_fullrank_metrics.csv`
- `orcid_company_craft_val2013_final_fullrank_metrics.json`
- `orcid_role_craft_val2013_final_fullrank_metrics.csv`
- `orcid_role_craft_val2013_final_fullrank_metrics.json`
