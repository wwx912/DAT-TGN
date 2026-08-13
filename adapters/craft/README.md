# CRAFT Baseline Adapter

This directory contains the minimal adapter needed to reproduce the CRAFT
baseline under the DAT-TGN evaluation protocol. Copy its files into the CRAFT
repository root:

`/path/to/CRAFT`

The adapter consists of three shared programs:

- `prepare_dat_tgn_craft_official.py`: converts processed DAT-TGN data to CRAFT input files
- `train_craft_dat_tgn.py`: trains CRAFT and performs validation-based epoch selection
- `evaluate_craft_dat_tgn_fullrank.py`: computes full-ranking MRR and Acc@K metrics

Two launchers reproduce the official dataset workflows:

- `run_craft_dat_tgn_val2013_official.sh`: ORCID Academic
- `run_craft_jeff_test2018_official.sh`: Jeff 2018 Resume

The aligned evaluation protocol is:

- validation selection: train histories <= 2012, validation labels = 2013
- final test: train histories <= 2013, test labels = 2014
- M = 1 only
- company full rank over 20,000 companies
- role full rank over 25 jobs
- metrics: MRR, Acc@1, Acc@5, Acc@10

Run the ORCID workflow:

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

Run the Jeff workflow:

```bash
cd /path/to/CRAFT

export JEFF_VAL_DATA_DIR=/path/to/jeff_resume_val2017
export JEFF_TEST_DATA_DIR=/path/to/jeff_resume_test2018

bash run_craft_jeff_test2018_official.sh 2>&1 | tee craft_jeff_test2018_official.log
```

Generated datasets, checkpoints, logs, and result files remain local and are
not included in this repository.
