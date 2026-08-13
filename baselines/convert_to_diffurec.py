# -*- coding: utf-8 -*-
"""Convert DAT_TGN-format career data into DiffuRec dataset.pkl files.

DiffuRec is a single-target sequential recommender. For DAT_TGN-style career
prediction we therefore export two datasets:
  - company sequence prediction
  - job sequence prediction

The conversion keeps the DAT_TGN temporal split. With the default settings,
history up to ``train_until`` is the pre-test history, the last historical item
is held out as DiffuRec validation, and the requested future horizon is used as
the test label. Test metadata keeps all labels so a custom DAT_TGN-compatible
evaluator can later compute full-rank MRR/Hits over all 2014 labels.
"""

import argparse
import json
import os
import pickle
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


def _build_histories(train, train_until):
    user_cnt, comp_cnt, job_cnt, _, train_job, train_comp, _, train_start, _ = train
    comp_histories = {}
    job_histories = {}
    raw_event_count = 0

    for uid, comps in train_comp.items():
        jobs = train_job.get(uid, [])
        starts = train_start.get(uid, [])
        rows = sorted(zip(comps, jobs, starts), key=lambda row: row[2])
        comp_seq = []
        job_seq = []
        for comp, job, time_id in rows:
            if int(time_id) > train_until:
                continue
            comp_local = _local_company_id(comp, user_cnt)
            job = int(job)
            if 0 <= comp_local < comp_cnt and 0 <= job < job_cnt:
                comp_seq.append(comp_local + 1)
                job_seq.append(job + 1)
                raw_event_count += 1
        if comp_seq:
            comp_histories[int(uid)] = comp_seq
            job_histories[int(uid)] = job_seq

    return comp_histories, job_histories, raw_event_count


def _future_labels(future_dict, uid, eval_time, *, user_cnt=0, is_company=False, item_cnt=0):
    labels = []
    for raw in future_dict.get(uid, {}).get(eval_time, set()):
        item = _local_company_id(raw, user_cnt) if is_company else int(raw)
        if 0 <= item < item_cnt:
            labels.append(item + 1)
    return sorted(set(labels))


def _make_dataset(histories, future_labels_by_user, test_users, item_cnt, test_user_limit):
    train = {}
    val = {}
    test = {}
    test_all = {}
    past_items = {}
    user_map = {}
    skipped = Counter()

    if test_user_limit > 0:
        test_users = test_users[:test_user_limit]

    kept = 0
    for uid in test_users:
        seq = histories.get(uid, [])
        labels = future_labels_by_user.get(uid, [])
        if not labels:
            skipped["no_horizon_label"] += 1
            continue
        if len(seq) < 2:
            skipped["history_too_short_for_validation"] += 1
            continue

        new_uid = kept
        user_map[uid] = new_uid
        train[new_uid] = list(seq[:-1])
        val[new_uid] = [int(seq[-1])]
        test[new_uid] = [int(labels[0])]
        test_all[new_uid] = [int(x) for x in labels]
        past_items[new_uid] = sorted(set(int(x) for x in seq))
        kept += 1

    smap = {raw_item: raw_item for raw_item in range(1, item_cnt + 1)}
    return {
        "train": train,
        "val": val,
        "test": test,
        "umap": user_map,
        "smap": smap,
        "test_all": test_all,
        "past_items": past_items,
        "conversion_note": {
            "item_ids": "1-based; 0 is reserved for DiffuRec padding",
            "val": "last pre-test historical item",
            "test": "first label at the requested DAT_TGN horizon for official DiffuRec trainer",
            "test_all": "all labels at the requested DAT_TGN horizon for DAT_TGN-compatible full-rank evaluation",
        },
        "skipped": dict(skipped),
    }


def _write_dataset(diffurec_root, dataset_name, payload, meta):
    out_dir = os.path.join(diffurec_root, "datasets", "data", dataset_name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "dataset.pkl"), "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(os.path.join(out_dir, "conversion_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return out_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, help="DAT_TGN-format dataset directory")
    parser.add_argument("--diffurec-root", default=os.path.join("..", "external", "DiffuRec"))
    parser.add_argument("--prefix", default="orcid_val2013_h1")
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--train-until", type=int, default=None)
    parser.add_argument("--test-user-limit", type=int, default=50000)
    parser.add_argument("--targets", nargs="+", default=["company", "job"], choices=["company", "job"])
    args = parser.parse_args()

    train_data, test_data = _load_dat_tgn(args.data_dir)
    user_cnt, comp_cnt, job_cnt, time_cnt = map(int, train_data[:4])
    future_companies, future_jobs, test_user_seed = test_data
    train_until = args.train_until
    if train_until is None:
        train_until = min(int(t) for _, t in test_user_seed) - 1
    eval_time = train_until + int(args.horizon)

    comp_histories, job_histories, event_count = _build_histories(train_data, train_until)
    seeded_users = [int(uid) for uid, _ in test_user_seed if int(uid) in comp_histories]

    written = {}
    if "company" in args.targets:
        comp_labels = {
            uid: _future_labels(
                future_companies,
                uid,
                eval_time,
                user_cnt=user_cnt,
                is_company=True,
                item_cnt=comp_cnt,
            )
            for uid in seeded_users
        }
        payload = _make_dataset(comp_histories, comp_labels, seeded_users, comp_cnt, args.test_user_limit)
        meta = {
            "source_data_dir": os.path.abspath(args.data_dir),
            "target": "company",
            "user_cnt": user_cnt,
            "item_cnt": comp_cnt,
            "time_cnt": time_cnt,
            "train_until": train_until,
            "eval_time": eval_time,
            "horizon": args.horizon,
            "raw_train_events": event_count,
            "users": len(payload["train"]),
            "skipped": payload["skipped"],
        }
        written["company"] = _write_dataset(args.diffurec_root, f"{args.prefix}_company", payload, meta)

    if "job" in args.targets:
        job_labels = {
            uid: _future_labels(future_jobs, uid, eval_time, item_cnt=job_cnt)
            for uid in seeded_users
        }
        payload = _make_dataset(job_histories, job_labels, seeded_users, job_cnt, args.test_user_limit)
        meta = {
            "source_data_dir": os.path.abspath(args.data_dir),
            "target": "job",
            "user_cnt": user_cnt,
            "item_cnt": job_cnt,
            "time_cnt": time_cnt,
            "train_until": train_until,
            "eval_time": eval_time,
            "horizon": args.horizon,
            "raw_train_events": event_count,
            "users": len(payload["train"]),
            "skipped": payload["skipped"],
        }
        written["job"] = _write_dataset(args.diffurec_root, f"{args.prefix}_job", payload, meta)

    print(json.dumps(written, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
