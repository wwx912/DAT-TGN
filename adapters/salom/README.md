# SALoM DAT_TGN Baseline Data Prep

This adapter converts the formal DAT_TGN ORCID val2013 role dataset into SALoM's
`processed_data/<dataset_name>/ml_*` format.

Formal protocol:

- source dataset: `long_term_orcid_academic_all_val2013_canon_top20000_min5_role_v2_textconf_min5`
- train history for final test: 1970-2013, `train_until=43`
- M=1 final label year: 2014, `eval_time=44`
- validation selection graph: train through 2012, validate on 2013
- company candidates: full rank over 20,000 companies
- role candidates: full rank over 25 roles
- evaluation user limit: `DAT_TGN_TEST_USER_LIMIT=50000`
- metrics: MRR, acc@1, acc@5, acc@10

Prepare data on the server from the DAT_TGN repo root:

```bash
cd /path/to/DAT-TGN
conda activate salom
export DAT_TGN_TEST_USER_LIMIT=50000
export DAT_TGN_VAL_USER_LIMIT=50000
bash salom_dat_tgn_official/run_prepare_salom_val2013_official.sh
```

Expected SALoM directories:

- `external/SALoM/processed_data/orcid_val2013_h1_company`
- `external/SALoM/processed_data/orcid_val2013_h1_role`
- `external/SALoM/processed_data/orcid_val2013_h1_company_valtrain`
- `external/SALoM/processed_data/orcid_val2013_h1_role_valtrain`

Each directory contains:

- `ml_<dataset_name>.csv`
- `ml_<dataset_name>.npy`
- `ml_<dataset_name>_node.npy`
- `dat_tgn_salom_mapping.pickle`
- `dat_tgn_salom_summary.json`

Important: SALoM's original `train_link_prediction.py` uses quantile time
splits and AP/AUC link prediction metrics. Do not use it unchanged for the
official DAT_TGN comparison. The processed files and mapping are the first step;
the training/evaluation script must use the fixed DAT_TGN split and full-candidate
ranking metrics above.

Run the aligned SALoM experiment:

```bash
cd /path/to/DAT-TGN
conda activate salom
export DAT_TGN_TEST_USER_LIMIT=50000
export DAT_TGN_VAL_USER_LIMIT=50000
export DAT_TGN_GPU=0
bash salom_dat_tgn_official/run_salom_dat_tgn_val2013_official.sh 2>&1 | tee salom_dat_tgn_val2013_official.log
```

This does:

- convert data if needed
- train `orcid_val2013_h1_company_valtrain` and validate on 2013 to select the company epoch
- train `orcid_val2013_h1_company` for that epoch count and test on 2014
- repeat the same validation-then-test flow for `orcid_val2013_h1_role`

Result files are written to `dat_tgn_salom_results_val2013/`.
