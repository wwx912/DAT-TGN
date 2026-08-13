#!/usr/bin/env python3
"""Prepare DAT_TGN ORCID data for a SALoM/DyGLib-style baseline.

This script reads DAT_TGN's formal train/test pickles and writes SALoM processed
data files:

  processed_data/<dataset_name>/ml_<dataset_name>.csv
  processed_data/<dataset_name>/ml_<dataset_name>.npy
  processed_data/<dataset_name>/ml_<dataset_name>_node.npy

The role task is named "role" in outputs, even though the legacy DAT_TGN pickle
fields are named train_job/future_jobs.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


FORMAL_DATASET = "long_term_orcid_academic_all_val2013_canon_top20000_min5_role_v2_textconf_min5"


def numpy_pickle_compat() -> None:
    try:
        numpy_core = importlib.import_module("numpy._core")
        numpy_core_multiarray = importlib.import_module("numpy._core.multiarray")
    except ImportError:
        numpy_core = np.core
        numpy_core_multiarray = np.core.multiarray
    sys.modules.setdefault("numpy._core", numpy_core)
    sys.modules.setdefault("numpy._core.multiarray", numpy_core_multiarray)


def load_dat_tgn(data_dir: str | os.PathLike[str]) -> tuple[tuple[Any, ...], tuple[Any, ...], dict[str, Any]]:
    numpy_pickle_compat()
    data_path = Path(data_dir)
    with (data_path / "train_data.pickle").open("rb") as f:
        train = pickle.load(f)["data"]
    with (data_path / "test_data.pickle").open("rb") as f:
        test = pickle.load(f)["data"]
    with (data_path / "preprocess_meta.json").open("r", encoding="utf-8") as f:
        meta = json.load(f)
    return train, test, meta


def assert_formal_config(train: tuple[Any, ...], meta: dict[str, Any], *, strict: bool) -> None:
    user_cnt, comp_cnt, job_cnt, _time_cnt, *_ = train
    checks = {
        "train_split_year": int(meta.get("train_split_year", -1)) == 2013,
        "year_base": int(meta.get("year_base", -1)) == 1970,
        "job_mode": str(meta.get("job_mode", "")) == "role",
        "company_topk": int(meta.get("company_topk", -1)) == 20000,
        "company_min_freq": int(meta.get("company_min_freq", -1)) == 5,
        "comp_cnt": int(comp_cnt) == 20000,
        "job_cnt": int(job_cnt) == 25,
        "user_cnt": int(user_cnt) == 4_793_819,
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed and strict:
        raise ValueError(
            "DAT_TGN data directory does not match the formal ORCID val2013 role config. "
            f"Failed checks: {', '.join(failed)}"
        )
    if failed:
        print(f"WARNING: non-formal DAT_TGN config checks failed: {failed}", file=sys.stderr)


def local_company_id(company_id: int, user_offset: int) -> int:
    company_id = int(company_id)
    return company_id - user_offset if company_id >= user_offset else company_id


def collect_histories(train: tuple[Any, ...], train_until: int) -> tuple[dict[int, list[tuple[int, int, int, int]]], int]:
    user_cnt, comp_cnt, job_cnt, _time_cnt, train_job, train_comp, train_dur, train_start, _ = train
    histories: dict[int, list[tuple[int, int, int, int]]] = {}
    max_duration = 1

    for uid, comps in train_comp.items():
        jobs = train_job.get(uid, [])
        starts = train_start.get(uid, [])
        durations = train_dur.get(uid, [1] * len(comps))
        seq: list[tuple[int, int, int, int]] = []
        for comp, job, start, dur in zip(comps, jobs, starts, durations):
            ts = int(start)
            if ts > train_until:
                continue
            c = local_company_id(int(comp), int(user_cnt))
            r = int(job)
            if 0 <= c < int(comp_cnt) and 0 <= r < int(job_cnt):
                d = max(int(dur), 1)
                max_duration = max(max_duration, d)
                seq.append((c, r, ts, d))
        if seq:
            histories[int(uid)] = sorted(seq, key=lambda x: (x[2], x[0], x[1]))

    return histories, int(max_duration)


def train_year_labels(
    train: tuple[Any, ...],
    raw_user_to_salom: dict[int, int],
    train_until: int,
    eval_time: int,
    task: str,
) -> tuple[list[int], int]:
    user_cnt, comp_cnt, job_cnt, _time_cnt, train_job, train_comp, _train_dur, train_start, _ = train
    eval_users: list[int] = []
    label_count = 0

    for uid, comps in train_comp.items():
        uid = int(uid)
        if uid not in raw_user_to_salom:
            continue
        jobs = train_job.get(uid, [])
        starts = train_start.get(uid, [])
        labels: set[int] = set()
        for comp, job, start in zip(comps, jobs, starts):
            if int(start) != int(eval_time):
                continue
            c = local_company_id(int(comp), int(user_cnt))
            r = int(job)
            if task == "company" and 0 <= c < int(comp_cnt):
                labels.add(c)
            elif task == "role" and 0 <= r < int(job_cnt):
                labels.add(r)
        if labels:
            eval_users.append(uid)
            label_count += len(labels)

    return sorted(eval_users), int(label_count)


def future_labels(
    test: tuple[Any, ...],
    train: tuple[Any, ...],
    raw_user_to_salom: dict[int, int],
    eval_time: int,
    task: str,
) -> tuple[list[int], int]:
    user_cnt, comp_cnt, job_cnt, *_ = train
    future_companies, future_jobs, test_user_seed = test
    label_table = future_companies if task == "company" else future_jobs
    eval_users: list[int] = []
    label_count = 0

    for uid, _seed in test_user_seed:
        uid = int(uid)
        if uid not in raw_user_to_salom:
            continue
        raw_labels = label_table.get(uid, {}).get(int(eval_time), set())
        labels: set[int] = set()
        for label in raw_labels:
            if task == "company":
                c = local_company_id(int(label), int(user_cnt))
                if 0 <= c < int(comp_cnt):
                    labels.add(c)
            else:
                r = int(label)
                if 0 <= r < int(job_cnt):
                    labels.add(r)
        if labels:
            eval_users.append(uid)
            label_count += len(labels)

    return eval_users, int(label_count)


def count_future_labels_for_users(
    test: tuple[Any, ...],
    train: tuple[Any, ...],
    users: list[int],
    eval_time: int,
    task: str,
) -> tuple[int, int]:
    user_cnt, comp_cnt, job_cnt, *_ = train
    future_companies, future_jobs, _test_user_seed = test
    label_table = future_companies if task == "company" else future_jobs
    users_with_labels = 0
    label_count = 0

    for uid in users:
        raw_labels = label_table.get(int(uid), {}).get(int(eval_time), set())
        labels: set[int] = set()
        for label in raw_labels:
            if task == "company":
                c = local_company_id(int(label), int(user_cnt))
                if 0 <= c < int(comp_cnt):
                    labels.add(c)
            else:
                r = int(label)
                if 0 <= r < int(job_cnt):
                    labels.add(r)
        if labels:
            users_with_labels += 1
            label_count += len(labels)

    return int(users_with_labels), int(label_count)


def eval_label_summary(
    train: tuple[Any, ...],
    test: tuple[Any, ...],
    meta: dict[str, Any],
    raw_user_to_salom: dict[int, int],
    train_until: int,
    horizon: int,
    task: str,
    user_limit: int,
) -> dict[str, Any]:
    eval_time = int(train_until) + int(horizon)
    formal_train_until = int(meta.get("train_until", int(meta["train_split_year"]) - int(meta["year_base"])))
    if eval_time <= formal_train_until:
        source = "train_data"
        eval_users, label_count = train_year_labels(train, raw_user_to_salom, train_until, eval_time, task)
        users_with_labels = len(eval_users)
        limited_users = eval_users[:user_limit] if user_limit > 0 else eval_users
        limited_user_map = {uid: raw_user_to_salom[uid] for uid in limited_users}
        _, limited_label_count = train_year_labels(
            train,
            limited_user_map,
            train_until,
            eval_time,
            task,
        )
        limited_users_with_labels = len(limited_users)
    else:
        source = "test_data"
        _future_companies, _future_jobs, test_user_seed = test
        eval_users = [int(uid) for uid, _ in test_user_seed if int(uid) in raw_user_to_salom]
        limited_users = eval_users[:user_limit] if user_limit > 0 else eval_users
        users_with_labels, label_count = count_future_labels_for_users(
            test,
            train,
            eval_users,
            eval_time,
            task,
        )
        limited_users_with_labels, limited_label_count = count_future_labels_for_users(
            test,
            train,
            limited_users,
            eval_time,
            task,
        )

    return {
        "eval_source": source,
        "horizon": int(horizon),
        "eval_time": int(eval_time),
        "eval_year": int(meta.get("year_base", 1970)) + int(eval_time),
        "eval_users_available": int(len(eval_users)),
        "eval_user_limit": int(user_limit),
        "eval_users_after_limit": int(len(limited_users)),
        "eval_users_with_labels_available": int(users_with_labels),
        "eval_labels_available": int(label_count),
        "eval_users_with_labels_after_limit": int(limited_users_with_labels),
        "eval_labels_after_limit": int(limited_label_count),
    }


def write_dataset(
    train: tuple[Any, ...],
    test: tuple[Any, ...],
    meta: dict[str, Any],
    *,
    task: str,
    dataset_name: str,
    salom_root: Path,
    train_until: int,
    horizon: int,
    node_feat_dim: int,
    user_limit: int,
) -> None:
    user_cnt, comp_cnt, job_cnt, time_cnt, *_ = train
    histories, max_duration = collect_histories(train, train_until)

    salom_user_to_raw = sorted(histories)
    raw_user_to_salom = {uid: idx + 1 for idx, uid in enumerate(salom_user_to_raw)}
    target_count = int(comp_cnt if task == "company" else job_cnt)
    target_offset = len(salom_user_to_raw)
    dst_min_idx = target_offset + 1
    num_nodes = target_offset + target_count

    rows: list[tuple[int, int, float, float, int]] = []
    feats: list[list[float]] = []
    edge_idx = 1
    role_den = max(int(job_cnt) - 1, 1)
    comp_den = max(int(comp_cnt) - 1, 1)
    time_den = max(int(time_cnt) - 1, 1)
    dur_den = float(np.log1p(max_duration))

    for raw_uid in salom_user_to_raw:
        src = raw_user_to_salom[raw_uid]
        for comp, role, ts, dur in histories[raw_uid]:
            if task == "company":
                dst = target_offset + comp + 1
                feat = [float(role) / role_den, float(np.log1p(dur) / dur_den), float(ts) / time_den]
            else:
                dst = target_offset + role + 1
                feat = [float(comp) / comp_den, float(np.log1p(dur) / dur_den), float(ts) / time_den]
            rows.append((src, dst, float(ts), 0.0, edge_idx))
            feats.append(feat)
            edge_idx += 1

    if not rows:
        raise RuntimeError(f"No training edges produced for {dataset_name}.")

    out_dir = salom_root / "processed_data" / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)

    graph_df = pd.DataFrame(rows, columns=["u", "i", "ts", "label", "idx"])
    graph_df["_feat_row"] = np.arange(len(graph_df), dtype=np.int64)
    graph_df = graph_df.sort_values(["ts", "u", "i", "idx"]).reset_index(drop=True)
    feat_order = graph_df["_feat_row"].to_numpy()
    graph_df = graph_df.drop(columns=["_feat_row"])
    graph_df["idx"] = np.arange(1, len(graph_df) + 1, dtype=np.int64)
    graph_df.to_csv(out_dir / f"ml_{dataset_name}.csv", index=False)

    edge_feats = np.asarray(feats, dtype=np.float32)[feat_order]
    edge_feats = np.vstack([np.zeros((1, edge_feats.shape[1]), dtype=np.float32), edge_feats])
    np.save(out_dir / f"ml_{dataset_name}.npy", edge_feats)

    node_feats = np.zeros((num_nodes + 1, int(node_feat_dim)), dtype=np.float32)
    np.save(out_dir / f"ml_{dataset_name}_node.npy", node_feats)

    eval_summary = eval_label_summary(
        train,
        test,
        meta,
        raw_user_to_salom,
        train_until,
        horizon,
        task,
        user_limit,
    )

    mapping = {
        "dataset_name": dataset_name,
        "task": task,
        "target_name": "company" if task == "company" else "role",
        "legacy_target_name": None if task == "company" else "job",
        "source": "DAT_TGN formal ORCID train_data/test_data",
        "data_dir_name": Path(str(meta.get("out_dir", FORMAL_DATASET))).name,
        "salom_root": str(salom_root),
        "train_until": int(train_until),
        "year_base": int(meta.get("year_base", 1970)),
        "train_split_year": int(train_until + int(meta.get("year_base", 1970))),
        "formal_train_split_year": int(meta.get("train_split_year", 2013)),
        "user_id_offset": int(user_cnt),
        "comp_cnt": int(comp_cnt),
        "role_cnt": int(job_cnt),
        "job_cnt": int(job_cnt),
        "time_cnt": int(time_cnt),
        "target_count": int(target_count),
        "target_offset": int(target_offset),
        "src_min_idx": 1,
        "dst_min_idx": int(dst_min_idx),
        "num_salom_nodes_without_padding": int(num_nodes),
        "num_train_users": int(len(salom_user_to_raw)),
        "num_train_edges": int(len(graph_df)),
        "node_feat_dim": int(node_feat_dim),
        "edge_feat_dim": int(edge_feats.shape[1]),
        "company_topk": int(meta.get("company_topk", comp_cnt)),
        "company_min_freq": int(meta.get("company_min_freq", -1)),
        "company_entity_resolution": str(meta.get("company_entity_resolution", "")),
        "job_mode": str(meta.get("job_mode", "")),
        "eval_protocol": {
            "m": int(horizon),
            "metrics": ["MRR", "acc@1", "acc@5", "acc@10"],
            "company_candidate_count": int(comp_cnt),
            "role_candidate_count": int(job_cnt),
            **eval_summary,
        },
        "raw_user_to_salom": raw_user_to_salom,
        "salom_user_to_raw": salom_user_to_raw,
    }
    with (out_dir / "dat_tgn_salom_mapping.pickle").open("wb") as f:
        pickle.dump(mapping, f, protocol=pickle.HIGHEST_PROTOCOL)

    public_summary = {k: v for k, v in mapping.items() if k not in {"raw_user_to_salom", "salom_user_to_raw"}}
    with (out_dir / "dat_tgn_salom_summary.json").open("w", encoding="utf-8") as f:
        json.dump(public_summary, f, ensure_ascii=False, indent=2)

    print(json.dumps({
        "dataset_name": dataset_name,
        "task": task,
        "train_until": int(train_until),
        "train_year_last": int(meta.get("year_base", 1970)) + int(train_until),
        "train_users": len(salom_user_to_raw),
        "train_edges": len(graph_df),
        "target_count": target_count,
        "eval_protocol": public_summary["eval_protocol"],
        "processed_dir": str(out_dir),
    }, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=os.environ.get("DAT_TGN_DATA_DIR", "dataset/" + FORMAL_DATASET))
    parser.add_argument("--salom-root", default=os.environ.get("SALOM_ROOT", "external/SALoM"))
    parser.add_argument("--task", choices=["company", "role", "both"], default="both")
    parser.add_argument("--company-dataset-name", default="orcid_val2013_h1_company")
    parser.add_argument("--role-dataset-name", default="orcid_val2013_h1_role")
    parser.add_argument("--train-until", type=int, default=None)
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--node-feat-dim", type=int, default=172)
    parser.add_argument("--test-user-limit", type=int, default=int(os.environ.get("DAT_TGN_TEST_USER_LIMIT", "0") or 0))
    parser.add_argument("--no-strict-main-config", action="store_true")
    args = parser.parse_args()

    train, test, meta = load_dat_tgn(args.data_dir)
    assert_formal_config(train, meta, strict=not args.no_strict_main_config)

    train_until = (
        int(args.train_until)
        if args.train_until is not None
        else int(meta.get("train_until", int(meta["train_split_year"]) - int(meta["year_base"])))
    )
    salom_root = Path(args.salom_root)

    if args.task in {"company", "both"}:
        write_dataset(
            train,
            test,
            meta,
            task="company",
            dataset_name=args.company_dataset_name,
            salom_root=salom_root,
            train_until=train_until,
            horizon=args.horizon,
            node_feat_dim=args.node_feat_dim,
            user_limit=args.test_user_limit,
        )
    if args.task in {"role", "both"}:
        write_dataset(
            train,
            test,
            meta,
            task="role",
            dataset_name=args.role_dataset_name,
            salom_root=salom_root,
            train_until=train_until,
            horizon=args.horizon,
            node_feat_dim=args.node_feat_dim,
            user_limit=args.test_user_limit,
        )


if __name__ == "__main__":
    main()
