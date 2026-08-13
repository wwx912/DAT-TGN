# -*- coding: utf-8 -*-
"""Convert DAT_TGN-format career data into RecBole benchmark files.

This exports two full-rank sequential recommendation datasets:
  - company prediction
  - job prediction

The generated files follow RecBole's benchmark format:
  <dataset>.train.inter
  <dataset>.valid.inter
  <dataset>.test.inter
  <dataset>.item

The split mirrors the DAT-TGN/DAT_TGN protocol as closely as possible:
  - histories up to train_until are used as pre-test history;
  - for validation, the last pre-test event is held out for users that appear
    in the horizon evaluation set;
  - test labels are all future labels at train_until + horizon;
  - all item ids are exported in the .item file so full ranking can include the
    complete company/job catalog.
"""

import argparse
import json
import os
import pickle
import sys
from collections import Counter

import numpy as np


HEADER = "user_id:token\titem_id:token\ttimestamp:float\titem_id_list:token_seq\ttimestamp_list:float_seq\n"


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
    raw_event_count = 0

    for uid, comps in train_comp.items():
        jobs = train_job.get(uid, [])
        starts = train_start.get(uid, [])
        rows = sorted(zip(comps, jobs, starts), key=lambda row: row[2])
        seq = []
        times = []
        for comp, job, time_id in rows:
            if int(time_id) > train_until:
                continue
            item = _local_company_id(comp, user_cnt) if target == "company" else int(job)
            if 0 <= item < item_cnt:
                seq.append(item + 1)
                times.append(int(time_id))
                raw_event_count += 1
        if seq:
            histories[int(uid)] = (seq, times)

    return histories, item_cnt, raw_event_count


def _future_labels(future_dict, uid, eval_time, item_cnt, *, user_cnt=0, is_company=False):
    labels = []
    for raw in future_dict.get(uid, {}).get(eval_time, set()):
        item = _local_company_id(raw, user_cnt) if is_company else int(raw)
        if 0 <= item < item_cnt:
            labels.append(item + 1)
    return sorted(set(labels))


def _row(uid, target, target_time, item_list, time_list):
    return (
        f"{uid}\t{target}\t{target_time}\t"
        f"{' '.join(map(str, item_list))}\t{' '.join(map(str, time_list))}\n"
    )


def _write_inter(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(HEADER)
        for row in rows:
            f.write(row)


def _write_item(path, item_cnt):
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("item_id:token\n")
        for item in range(1, item_cnt + 1):
            f.write(f"{item}\n")


def _make_rows(histories, eval_users, labels_by_user, train_until, eval_time):
    train_rows = []
    valid_rows = []
    test_rows = []
    skipped = Counter()
    eval_user_set = set(eval_users)
    used_eval_users = []

    for uid, (seq, times) in histories.items():
        if uid in eval_user_set:
            train_seq = seq[:-1]
            train_times = times[:-1]
        else:
            train_seq = seq
            train_times = times
        for idx in range(1, len(train_seq)):
            train_rows.append(_row(uid, train_seq[idx], train_times[idx], train_seq[:idx], train_times[:idx]))

    for uid in eval_users:
        seq_times = histories.get(uid)
        if not seq_times:
            skipped["no_history"] += 1
            continue
        seq, times = seq_times
        labels = labels_by_user.get(uid, [])
        if not labels:
            skipped["no_horizon_label"] += 1
            continue
        if len(seq) < 2:
            skipped["history_too_short_for_validation"] += 1
            continue

        valid_rows.append(_row(uid, seq[-1], times[-1], seq[:-1], times[:-1]))
        for label in labels:
            test_rows.append(_row(uid, label, eval_time, seq, times))
        used_eval_users.append(uid)

    meta = {
        "train_rows": len(train_rows),
        "valid_rows": len(valid_rows),
        "test_rows": len(test_rows),
        "eval_users": len(used_eval_users),
        "skipped": dict(skipped),
        "train_until": int(train_until),
        "eval_time": int(eval_time),
    }
    return train_rows, valid_rows, test_rows, meta


def _export_target(args, train_data, test_data, target, train_until, eval_time):
    user_cnt = int(train_data[0])
    future_companies, future_jobs, test_user_seed = test_data
    histories, item_cnt, raw_event_count = _build_histories(train_data, train_until, target)
    seeded_users = [int(uid) for uid, _ in test_user_seed if int(uid) in histories]
    if args.test_user_limit > 0:
        seeded_users = seeded_users[: args.test_user_limit]

    if target == "company":
        labels_by_user = {
            uid: _future_labels(
                future_companies,
                uid,
                eval_time,
                item_cnt,
                user_cnt=user_cnt,
                is_company=True,
            )
            for uid in seeded_users
        }
    else:
        labels_by_user = {
            uid: _future_labels(future_jobs, uid, eval_time, item_cnt)
            for uid in seeded_users
        }

    train_rows, valid_rows, test_rows, meta = _make_rows(histories, seeded_users, labels_by_user, train_until, eval_time)
    dataset_name = f"{args.prefix}_{target}"
    out_dir = os.path.join(args.recbole_root, "dataset", dataset_name)
    os.makedirs(out_dir, exist_ok=True)

    _write_inter(os.path.join(out_dir, f"{dataset_name}.train.inter"), train_rows)
    _write_inter(os.path.join(out_dir, f"{dataset_name}.valid.inter"), valid_rows)
    _write_inter(os.path.join(out_dir, f"{dataset_name}.test.inter"), test_rows)
    _write_item(os.path.join(out_dir, f"{dataset_name}.item"), item_cnt)

    meta.update(
        {
            "source_data_dir": os.path.abspath(args.data_dir),
            "target": target,
            "dataset_name": dataset_name,
            "item_cnt": item_cnt,
            "raw_train_events": raw_event_count,
            "recbole_note": "Use benchmark_filename ['train', 'valid', 'test'] and alias_of_item_id ['item_id_list'].",
        }
    )
    with open(os.path.join(out_dir, "conversion_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return out_dir, meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--recbole-root", default=os.path.join("..", "external", "RecBole"))
    parser.add_argument("--prefix", default="orcid_val2013_h1")
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--train-until", type=int, default=None)
    parser.add_argument("--test-user-limit", type=int, default=50000)
    parser.add_argument("--targets", nargs="+", default=["company", "job"], choices=["company", "job"])
    args = parser.parse_args()

    train_data, test_data = _load_dat_tgn(args.data_dir)
    if args.train_until is None:
        train_until = min(int(t) for _, t in test_data[2]) - 1
    else:
        train_until = int(args.train_until)
    eval_time = train_until + int(args.horizon)

    written = {}
    for target in args.targets:
        out_dir, meta = _export_target(args, train_data, test_data, target, train_until, eval_time)
        written[target] = {"path": out_dir, "meta": meta}
    print(json.dumps(written, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
