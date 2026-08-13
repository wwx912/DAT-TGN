# Data Preparation

Raw and processed data are intentionally excluded from the repository.

## Serialized Input Schema

`train_data.pickle` stores a dictionary whose `data` field contains:

```python
(
    user_count,
    organization_count,
    job_count,
    time_count,
    train_jobs,
    train_organizations,
    train_durations,
    train_start_times,
    entity_first_seen_times,
)
```

The four training dictionaries map each user ID to aligned sequences of job IDs, organization IDs, durations, and integer start times.

`test_data.pickle` stores a dictionary whose `data` field contains:

```python
(
    user_future_organizations,
    user_future_jobs,
    test_users,
)
```

Future-label dictionaries map a user ID to time-indexed lists of labels. IDs are zero-based; organization IDs may be stored either as local IDs or offset by the user count, and the loader normalizes them.

## ORCID Academic

Download the public ORCID activities archives from ORCID, then run:

```bash
python data/build_orcid_academic_dataset.py \
  --archives-dir /path/to/ORCID_public_data \
  --csv-dir dataset/orcid_academic_csv \
  --out-dir dataset/long_term_orcid_academic \
  --train-split-year 2013 \
  --job-mode role \
  --company-topk 20000 \
  --company-min-freq 5
```

Use `--skip-parse` to rebuild serialized data from an existing parsed CSV directory.

## Jeff 2018 Resume

After obtaining the structured resume source separately, place `jeff_experience_expanded.csv` in a local source directory and run:

```bash
python data/build_jeff_resume_dataset.py \
  --source-dir /path/to/jeff_resume_source \
  --out-root dataset
```

The builder creates validation and final-test temporal splits.

## Cadre Career

The raw Cadre Career records cannot be distributed. Authorized users can run:

```bash
python data/build_cadre_career_dataset.py \
  --source-dir /path/to/authorized_workbooks \
  --raw-out-dir dataset/cadre_raw \
  --processed-out-dir dataset/long_term_cadre \
  --train-split-year 2024
```

The pipeline removes direct identifiers from model inputs and creates normalized organization, job, duration, and gap sequences. Keep all generated outputs private unless their release has been separately approved.
