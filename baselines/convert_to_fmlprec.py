# -*- coding: utf-8 -*-
"""Convert DAT_TGN-format career data into FMLP-Rec sequence files.

FMLP-Rec is a single-item sequential recommender. This script exports two files:
  data/orcid_val2013_h1_company.txt
  data/orcid_val2013_h1_job.txt

Each line is a user sequence ending with the target at train_until + horizon.
The item immediately before that target is the validation target used by the
official FMLP-Rec trainer. Sample files are also generated because the original
loader expects them, although we recommend running with --full_sort.
"""

import argparse
import json
import os
import pickle
import random
import sys
from collections import Counter

import numpy as np


def _numpy_pickle_compat():
    sys.modules.setdefault("numpy._core", np.core)
    sys.modules.setdefault("numpy._core.multiarray", np.core.multiarray)


def _load_dat_tgn(data_dir):
    _numpy_pickle_compat()
    with open(os.path.join(data_dir, "train_data.pickle"), "rb") as f:
        train = pickle.load(f)["data"]
    with open(os.path.join(data_dir, "test_data.pickle"), "rb") as f:
        test = pickle.load(f)["data"]
    return train, test


def _local_company_id(company_id, user_cnt):
    company_id = int(company_id)
    return company_id - user_cnt if company_id >= user_cnt else company_id


def _build_histories(train, train_until, target):
    user_cnt, comp_cnt, job_cnt, _, train_job, train_comp, _, train_start, _ = train
    item_cnt = int(comp_cnt if target == "company" else job_cnt)
    histories = {}
    event_count = 0

    for uid, comps in train_comp.items():
        jobs = train_job.get(uid, [])
        starts = train_start.get(uid, [])
        rows = sorted(zip(comps, jobs, starts), key=lambda row: row[2])
        seq = []
        for comp, job, time_id in rows:
            if int(time_id) > train_until:
                continue
            item = _local_company_id(comp, user_cnt) if target == "company" else int(job)
            if 0 <= item < item_cnt:
                seq.append(item + 1)
                event_count += 1
        if seq:
            histories[int(uid)] = seq
    return histories, item_cnt, event_count


def _future_labels(future_dict, uid, eval_time, item_cnt, *, user_cnt=0, is_company=False):
    labels = []
    for raw in future_dict.get(uid, {}).get(eval_time, set()):
        item = _local_company_id(raw, user_cnt) if is_company else int(raw)
        if 0 <= item < item_cnt:
            labels.append(item + 1)
    return sorted(set(labels))


def _sample_negatives(seq, item_cnt, sample_num, rng):
    seen = set(int(x) for x in seq)
    pool = [item for item in range(1, item_cnt + 1) if item not in seen]
    if not pool:
        pool = list(range(1, item_cnt + 1))
    if len(pool) >= sample_num:
        return rng.sample(pool, sample_num)
    return [rng.choice(pool) for _ in range(sample_num)]


def _export_target(args, train_data, test_data, target, train_until, eval_time):
    user_cnt = int(train_data[0])
    future_companies, future_jobs, test_user_seed = test_data
    histories, item_cnt, event_count = _build_histories(train_data, train_until, target)
    seeded_users = [int(uid) for uid, _ in test_user_seed if int(uid) in histories]
    if args.test_user_limit > 0:
        seeded_users = seeded_users[: args.test_user_limit]

    future_dict = future_companies if target == "company" else future_jobs
    labels_by_user = {}
    for uid in seeded_users:
        labels_by_user[uid] = _future_labels(
            future_dict,
            uid,
            eval_time,
            item_cnt,
            user_cnt=user_cnt,
            is_company=(target == "company"),
        )

    dataset_name = f"{args.prefix}_{target}"
    out_dir = args.fmlprec_data_dir
    os.makedirs(out_dir, exist_ok=True)
    data_path = os.path.join(out_dir, f"{dataset_name}.txt")
    sample_path = os.path.join(out_dir, f"{dataset_name}_sample.txt")
    all_labels_path = os.path.join(out_dir, f"{dataset_name}_all_labels.json")

    rng = random.Random(args.seed)
    skipped = Counter()
    kept = 0
    all_labels = {}
    with open(data_path, "w", encoding="utf-8", newline="") as data_f, open(
        sample_path, "w", encoding="utf-8", newline=""
    ) as sample_f:
        for uid in seeded_users:
            seq = histories.get(uid, [])
            labels = labels_by_user.get(uid, [])
            if not labels:
                skipped["no_horizon_label"] += 1
                continue
            if len(seq) < 2:
                skipped["history_too_short_for_validation"] += 1
                continue
            line_seq = seq + [labels[0]]
            data_f.write(f"{kept} {' '.join(map(str, line_seq))}\n")
            negatives = _sample_negatives(line_seq, item_cnt, args.sample_num, rng)
            sample_f.write(f"{kept} {' '.join(map(str, negatives))}\n")
            all_labels[str(kept)] = labels
            kept += 1

    with open(all_labels_path, "w", encoding="utf-8") as f:
        json.dump(all_labels, f, ensure_ascii=False)

    meta = {
        "source_data_dir": os.path.abspath(args.data_dir),
        "target": target,
        "dataset_name": dataset_name,
        "item_cnt": item_cnt,
        "train_until": int(train_until),
        "eval_time": int(eval_time),
        "horizon": int(args.horizon),
        "users": kept,
        "raw_train_events": event_count,
        "skipped": dict(skipped),
        "data_file": os.path.abspath(data_path),
        "sample_file": os.path.abspath(sample_path),
        "all_labels_file": os.path.abspath(all_labels_path),
        "note": "Official FMLP-Rec uses the last item as test and second-last item as validation. Extra labels are stored separately.",
    }
    with open(os.path.join(out_dir, f"{dataset_name}_conversion_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--fmlprec-data-dir", default=os.path.join("..", "external", "FMLP-Rec", "data"))
    parser.add_argument("--prefix", default="orcid_val2013_h1")
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--train-until", type=int, default=None)
    parser.add_argument("--test-user-limit", type=int, default=50000)
    parser.add_argument("--targets", nargs="+", default=["company", "job"], choices=["company", "job"])
    parser.add_argument("--sample-num", type=int, default=99)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    train_data, test_data = _load_dat_tgn(args.data_dir)
    train_until = min(int(t) for _, t in test_data[2]) - 1 if args.train_until is None else int(args.train_until)
    eval_time = train_until + int(args.horizon)

    written = {}
    for target in args.targets:
        written[target] = _export_target(args, train_data, test_data, target, train_until, eval_time)
    print(json.dumps(written, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
