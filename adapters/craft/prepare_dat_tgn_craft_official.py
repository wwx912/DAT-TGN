#!/usr/bin/env python3
"""Prepare DAT_TGN-format ORCID data for the CRAFT baseline.

Run this script from the CRAFT repository root. It reads DAT_TGN's
train_data.pickle/test_data.pickle/preprocess_meta.json and writes DyGLib-style
files under data/<dataset_name>/ together with a DAT_TGN mapping pickle.
"""

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def numpy_pickle_compat():
    sys.modules.setdefault("numpy._core", np.core)
    sys.modules.setdefault("numpy._core.multiarray", np.core.multiarray)


def load_dat_tgn(data_dir):
    numpy_pickle_compat()
    data_dir = Path(data_dir)
    with (data_dir / "train_data.pickle").open("rb") as f:
        train = pickle.load(f)["data"]
    with (data_dir / "test_data.pickle").open("rb") as f:
        test = pickle.load(f)["data"]
    with (data_dir / "preprocess_meta.json").open("r", encoding="utf-8") as f:
        meta = json.load(f)
    return train, test, meta


def local_company_id(company_id, user_offset):
    company_id = int(company_id)
    return company_id - user_offset if company_id >= user_offset else company_id


def collect_histories(train, train_until):
    user_cnt, comp_cnt, job_cnt, time_cnt, train_job, train_comp, train_dur, train_start, _ = train
    histories = {}
    max_duration = 1
    for uid, comps in train_comp.items():
        jobs = train_job.get(uid, [])
        starts = train_start.get(uid, [])
        durations = train_dur.get(uid, [1] * len(comps))
        seq = []
        for comp, job, start, dur in zip(comps, jobs, starts, durations):
            if int(start) > train_until:
                continue
            c = local_company_id(comp, user_cnt)
            j = int(job)
            if 0 <= c < comp_cnt and 0 <= j < job_cnt:
                d = max(int(dur), 1)
                max_duration = max(max_duration, d)
                seq.append((c, j, int(start), d))
        if seq:
            histories[int(uid)] = sorted(seq, key=lambda x: (x[2], x[0], x[1]))
    return histories, int(max_duration)


def build_dataset(train, test, meta, task, dataset_name, node_feat_dim, train_until_override=None):
    user_cnt, comp_cnt, job_cnt, time_cnt, *_ = train
    train_until = (
        int(train_until_override)
        if train_until_override is not None
        else int(meta.get("train_until", int(meta["train_split_year"]) - int(meta["year_base"])))
    )
    histories, max_duration = collect_histories(train, train_until)

    craft_user_to_raw = sorted(histories)
    raw_user_to_craft = {uid: idx + 1 for idx, uid in enumerate(craft_user_to_raw)}
    target_count = int(comp_cnt if task == "company" else job_cnt)
    target_offset = len(craft_user_to_raw)
    dst_min_idx = target_offset + 1
    num_nodes = target_offset + target_count

    rows = []
    feats = []
    edge_idx = 1
    job_den = max(int(job_cnt) - 1, 1)
    comp_den = max(int(comp_cnt) - 1, 1)
    time_den = max(int(time_cnt) - 1, 1)
    dur_den = np.log1p(max_duration)

    for raw_uid in craft_user_to_raw:
        src = raw_user_to_craft[raw_uid]
        for comp, job, ts, dur in histories[raw_uid]:
            if task == "company":
                dst = target_offset + comp + 1
                feat = [float(job) / job_den, float(np.log1p(dur) / dur_den), float(ts) / time_den]
            else:
                dst = target_offset + job + 1
                feat = [float(comp) / comp_den, float(np.log1p(dur) / dur_den), float(ts) / time_den]
            rows.append((src, dst, float(ts), 0.0, edge_idx))
            feats.append(feat)
            edge_idx += 1

    out_dir = Path("data") / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)

    graph_df = pd.DataFrame(rows, columns=["u", "i", "ts", "label", "idx"])
    graph_df["_feat_row"] = np.arange(len(graph_df), dtype=np.int64)
    graph_df = graph_df.sort_values(["ts", "u", "i", "idx"]).reset_index(drop=True)
    feat_order = graph_df["_feat_row"].to_numpy()
    graph_df = graph_df.drop(columns=["_feat_row"])
    graph_df["idx"] = np.arange(1, len(graph_df) + 1, dtype=np.int64)
    graph_df.to_csv(out_dir / f"ml_{dataset_name}.csv", index=False)

    edge_feats = np.asarray(feats, dtype=np.float32)
    if len(edge_feats) == 0:
        raise RuntimeError("No training edges were produced.")
    edge_feats = edge_feats[feat_order]
    edge_feats = np.vstack([np.zeros((1, edge_feats.shape[1]), dtype=np.float32), edge_feats])
    np.save(out_dir / f"ml_{dataset_name}.npy", edge_feats)

    node_feats = np.zeros((num_nodes + 1, int(node_feat_dim)), dtype=np.float32)
    np.save(out_dir / f"ml_{dataset_name}_node.npy", node_feats)

    _, _, test_user_seed = test
    test_users = [int(uid) for uid, _ in test_user_seed if int(uid) in raw_user_to_craft]
    limit = int(os.environ.get("DAT_TGN_TEST_USER_LIMIT", "0") or 0)
    limited_test_users = test_users[:limit] if limit > 0 else test_users

    mapping = {
        "dataset_name": dataset_name,
        "task": task,
        "source": "DAT_TGN train_data.pickle",
        "train_until": int(train_until),
        "year_base": int(meta.get("year_base", 1970)),
        "train_split_year": int(train_until + int(meta.get("year_base", 1970))),
        "user_id_offset": int(user_cnt),
        "comp_cnt": int(comp_cnt),
        "job_cnt": int(job_cnt),
        "time_cnt": int(time_cnt),
        "target_count": int(target_count),
        "target_offset": int(target_offset),
        "dst_min_idx": int(dst_min_idx),
        "src_min_idx": 1,
        "num_craft_nodes_without_padding": int(num_nodes),
        "num_train_users": int(len(craft_user_to_raw)),
        "num_train_edges": int(len(graph_df)),
        "num_test_users_available": int(len(test_users)),
        "num_test_users_after_env_limit": int(len(limited_test_users)),
        "raw_user_to_craft": raw_user_to_craft,
        "craft_user_to_raw": craft_user_to_raw,
    }
    with (out_dir / "dat_tgn_craft_mapping.pickle").open("wb") as f:
        pickle.dump(mapping, f, protocol=pickle.HIGHEST_PROTOCOL)
    with (out_dir / "dat_tgn_craft_summary.json").open("w", encoding="utf-8") as f:
        json.dump({k: v for k, v in mapping.items() if k not in {"raw_user_to_craft", "craft_user_to_raw"}},
                  f, ensure_ascii=False, indent=2)

    print(json.dumps({
        "dataset_name": dataset_name,
        "task": task,
        "train_until": train_until,
        "train_users": len(craft_user_to_raw),
        "train_edges": len(graph_df),
        "target_count": target_count,
        "test_users_available": len(test_users),
        "test_users_after_DAT_TGN_TEST_USER_LIMIT": len(limited_test_users),
        "processed_dir": str(out_dir),
    }, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=os.environ.get("DAT_TGN_DATA_DIR", "/path/to/processed_dataset"))
    parser.add_argument("--task", choices=["company", "role", "both"], default="both")
    parser.add_argument("--company-dataset-name", default="orcid_company_craft")
    parser.add_argument("--role-dataset-name", default="orcid_role_craft")
    parser.add_argument("--node-feat-dim", type=int, default=172)
    parser.add_argument(
        "--train-until",
        type=int,
        default=None,
        help="DAT_TGN relative time id used as CRAFT training cutoff. "
             "For val2013 selection use 42; for final test2014 training use 43.",
    )
    args = parser.parse_args()

    train, test, meta = load_dat_tgn(args.data_dir)
    if args.task in {"company", "both"}:
        build_dataset(train, test, meta, "company", args.company_dataset_name, args.node_feat_dim, args.train_until)
    if args.task in {"role", "both"}:
        build_dataset(train, test, meta, "role", args.role_dataset_name, args.node_feat_dim, args.train_until)


if __name__ == "__main__":
    main()
