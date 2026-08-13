# DAT-TGN

Official implementation of **Duration-Aware Ternary Temporal Graph Network for Career Trajectory Prediction**.

DAT-TGN represents career histories as continuous-time individual-job-organization events. It combines duration-aware temporal encoding, dynamic memory updates, temporal neighborhood modeling, ternary perspective aggregation, triple contrastive learning, and multi-task prediction heads for next-organization and next-job prediction.

## Authors

Wangxuan Wu, Hui Wang, Qiwei Hua, Lei Chen, Yicong Li, and Shuai Xu.

## Repository Layout

```text
DAT_TGN.py          core model and evaluation components
train.py            paper training and full-ranking evaluation entry point
data/               dataset builders and format documentation
scripts/            experiment and baseline launchers
baselines/          baseline implementations and format converters
adapters/           adapters for selected external baselines
configs/            baseline configuration files
```

## Installation

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For GPU training, install the PyTorch build matching your CUDA version before installing the remaining dependencies.

## Data

The repository does not contain raw records, generated datasets, or trained checkpoints.

- **ORCID Academic** is built from the public ORCID activities archives with `data/build_orcid_academic_dataset.py`.
- **Jeff 2018 Resume** is converted with `data/build_jeff_resume_dataset.py` after the source dataset is obtained separately.
- **Cadre Career** cannot be released because the raw records are sensitive. The anonymization and preprocessing procedure is provided in `data/build_cadre_career_dataset.py` and `data/preprocess_career_data.py`.

Every processed dataset directory consumed by DAT-TGN must contain:

```text
train_data.pickle
test_data.pickle
```

Optional metadata files are:

```text
mappings.pickle
job_aux.pickle
preprocess_meta.json
```

See `data/README.md` for the serialized schema and preprocessing commands.

## Training

A direct training run uses the core entry point:

```bash
DAT_TGN_DATA_DIR=dataset/long_term_orcid_academic \
DAT_TGN_DEVICE=cuda:0 \
DAT_TGN_EPOCHS=30 \
DAT_TGN_TRAIN_BATCH=256 \
DAT_TGN_EMB_DIM=128 \
DAT_TGN_HORIZON=1 \
DAT_TGN_RESULT_DIR=results/orcid \
python train.py
```

The paper launcher documents the available `DAT_TGN_*` environment settings for model, ablation, and optimization options.

The paper experiment launcher performs validation-based epoch selection, hyperparameter studies, ablations, and final temporal testing:

```bash
DATASET=orcid MODE=all bash scripts/run_dat_tgn_paper_experiments.sh
DATASET=cadre MODE=all bash scripts/run_dat_tgn_paper_experiments.sh
```

Dataset and output paths can be overridden with the environment variables documented in the launcher.

## Baselines

Lightweight baselines and format converters are under `baselines/`. Adapters under `adapters/` expect the corresponding third-party repositories to be downloaded separately; those repositories are not vendored here.

## Evaluation Protocol

The code uses temporal extrapolation. Historical events form the training graph and later events form validation or test labels. It reports full-ranking MRR and Acc@1/5/10 for organization and job prediction. Previously visited organizations are filtered except when the repeated organization is the target; concurrent ground-truth labels are filtered for job ranking.

## Citation

The publisher DOI is not yet included in this repository. Until the final bibliographic record is available, cite the paper by title and authors:

```bibtex
@inproceedings{wu2026dattgn,
  title     = {Duration-Aware Ternary Temporal Graph Network for Career Trajectory Prediction},
  author    = {Wu, Wangxuan and Wang, Hui and Hua, Qiwei and Chen, Lei and Li, Yicong and Xu, Shuai},
  year      = {2026}
}
```

## License

No open-source license has been selected yet. The source is publicly available for inspection and academic reproducibility; reuse and redistribution permissions remain reserved until a license is added.
