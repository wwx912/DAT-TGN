#!/usr/bin/env python3
"""Evaluate a trained CRAFT checkpoint with DAT_TGN full-candidate ranking."""

import argparse
import csv
import json
import os
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from models.CRAFT import CRAFT
from utils.DataLoader import Data
from utils.utils import get_neighbor_sampler


def numpy_pickle_compat():
    sys.modules.setdefault("numpy._core", np.core)
    sys.modules.setdefault("numpy._core.multiarray", np.core.multiarray)


def local_company_id(company_id, user_offset):
    company_id = int(company_id)
    return company_id - user_offset if company_id >= user_offset else company_id


def load_craft_processed(dataset_name):
    graph_df = pd.read_csv(f"./data/{dataset_name}/ml_{dataset_name}.csv")
    data = Data(
        src_node_ids=graph_df.u.values.astype(np.longlong),
        dst_node_ids=graph_df.i.values.astype(np.longlong),
        node_interact_times=graph_df.ts.values.astype(np.float64),
        edge_ids=graph_df.idx.values.astype(np.longlong),
        labels=graph_df.label.values,
    )
    return data


def load_mapping(dataset_name):
    with Path(f"./data/{dataset_name}/dat_tgn_craft_mapping.pickle").open("rb") as f:
        return pickle.load(f)


def load_dat_tgn_eval(data_dir, mapping, user_limit, eval_source="test", eval_time=None):
    numpy_pickle_compat()
    data_dir = Path(data_dir)
    with (data_dir / "train_data.pickle").open("rb") as f:
        train = pickle.load(f)["data"]
    with (data_dir / "test_data.pickle").open("rb") as f:
        test = pickle.load(f)["data"]

    user_cnt, comp_cnt, job_cnt, _, train_job, train_comp, _, train_start, _ = train
    train_until = int(mapping["train_until"])
    raw_to_craft = mapping["raw_user_to_craft"]

    histories = {}
    past_targets = {}
    task = mapping["task"]
    for uid, comps in train_comp.items():
        uid = int(uid)
        if uid not in raw_to_craft:
            continue
        jobs = train_job.get(uid, [])
        starts = train_start.get(uid, [])
        seq = []
        targets = set()
        for comp, job, ts in zip(comps, jobs, starts):
            if int(ts) <= train_until:
                c = local_company_id(comp, user_cnt)
                j = int(job)
                if 0 <= c < comp_cnt and 0 <= j < job_cnt:
                    seq.append((c, j, int(ts)))
                    targets.add(c if task == "company" else j)
        if seq:
            histories[uid] = seq
            past_targets[uid] = targets

    eval_source = str(eval_source).lower()
    if eval_source in {"test", "test_data", "future"}:
        future_companies, future_jobs, test_user_seed = test
        eval_users = [int(uid) for uid, _ in test_user_seed if int(uid) in histories and int(uid) in raw_to_craft]
    elif eval_source in {"train_year", "validation", "val"}:
        if eval_time is None:
            eval_time = train_until + 1
        eval_time = int(eval_time)
        future_companies = {}
        future_jobs = {}
        users_with_labels = set()
        for uid, comps in train_comp.items():
            uid = int(uid)
            if uid not in histories or uid not in raw_to_craft:
                continue
            jobs = train_job.get(uid, [])
            starts = train_start.get(uid, [])
            comp_labels = set()
            job_labels = set()
            for comp, job, ts in zip(comps, jobs, starts):
                if int(ts) == eval_time:
                    c = local_company_id(comp, user_cnt)
                    j = int(job)
                    if 0 <= c < comp_cnt and 0 <= j < job_cnt:
                        comp_labels.add(int(comp))
                        job_labels.add(j)
            if comp_labels or job_labels:
                users_with_labels.add(uid)
                if comp_labels:
                    future_companies[uid] = {eval_time: comp_labels}
                if job_labels:
                    future_jobs[uid] = {eval_time: job_labels}
        eval_users = sorted(users_with_labels)
    else:
        raise ValueError(f"Unknown eval_source: {eval_source}")

    if user_limit > 0:
        eval_users = eval_users[:user_limit]
    return {
        "histories": histories,
        "past_targets": past_targets,
        "future_companies": future_companies,
        "future_jobs": future_jobs,
        "eval_users": eval_users,
        "user_id_offset": int(user_cnt),
        "comp_cnt": int(comp_cnt),
        "job_cnt": int(job_cnt),
        "train_until": train_until,
        "year_base": int(mapping.get("year_base", 1970)),
        "eval_source": eval_source,
        "eval_time": int(eval_time) if eval_time is not None else None,
    }


def metric_summary(ranks):
    if not ranks:
        return {"mrr": 0.0, "acc1": 0.0, "acc5": 0.0, "acc10": 0.0}
    ranks = np.asarray(ranks, dtype=np.float64)
    return {
        "mrr": float(np.mean(1.0 / ranks)),
        "acc1": float(np.mean(ranks <= 1) * 100.0),
        "acc5": float(np.mean(ranks <= 5) * 100.0),
        "acc10": float(np.mean(ranks <= 10) * 100.0),
    }


def filtered_rank(scores, label, filtered):
    scores = np.asarray(scores, dtype=np.float64).copy()
    finite = np.isfinite(scores)
    if not finite.all():
        if finite.any():
            floor = float(np.min(scores[finite]) - 1.0)
            scores[~finite] = floor
        else:
            scores[:] = 0.0
    pos = scores[int(label)]
    higher = int(np.sum(scores > pos))
    equal_other = int(np.sum(scores == pos)) - 1
    if filtered:
        ids = np.fromiter((int(x) for x in filtered if 0 <= int(x) < scores.shape[0] and int(x) != int(label)), dtype=np.int64)
        if ids.size:
            higher -= int(np.sum(scores[ids] > pos))
            equal_other -= int(np.sum(scores[ids] == pos))
    # Average-rank tie handling. Without this, all tied candidates are counted
    # as rank 1, which badly inflates random/untrained CRAFT checkpoints.
    return float(higher + 1 + max(equal_other, 0) / 2.0)


def checkpoint_path(dataset_name, seed):
    run_name = f"CRAFT_seed{seed}"
    folder = Path("saved_models") / "dat_tgn_craft" / dataset_name / run_name
    return folder / f"{run_name}.pkl"


def load_checkpoint(path, map_location="cpu"):
    obj = torch.load(path, map_location=map_location)
    if isinstance(obj, dict) and "model_state_dict" in obj:
        return obj
    if isinstance(obj, dict):
        return {"model_state_dict": obj, "config": {}}
    raise ValueError(f"Unsupported checkpoint format: {path}")


def build_craft_model(mapping, args, checkpoint=None):
    cfg = {}
    if checkpoint is not None:
        cfg.update(checkpoint.get("config", {}))
    get = lambda key, default: cfg.get(key, getattr(args, key, default))
    model = CRAFT(
        n_layers=int(get("num_layers", 2)),
        n_heads=int(get("num_heads", 2)),
        hidden_size=int(get("embedding_size", 64)),
        hidden_dropout_prob=float(get("hidden_dropout", 0.1)),
        attn_dropout_prob=float(get("attn_dropout_prob", 0.1)),
        hidden_act=str(get("hidden_act", "gelu")),
        layer_norm_eps=float(get("layer_norm_eps", 1e-12)),
        initializer_range=float(get("initializer_range", 0.02)),
        n_nodes=int(mapping["target_count"]),
        max_seq_length=int(get("num_neighbors", 30)),
        device=args.device,
        loss_type=str(get("loss", "BPR")),
        use_pos=bool(get("use_pos", True)),
        input_cat_time_intervals=bool(get("input_cat_time_intervals", False)),
        output_cat_time_intervals=bool(get("output_cat_time_intervals", True)),
        output_cat_repeat_times=bool(get("output_cat_repeat_times", True)),
        num_output_layer=int(get("num_output_layer", 2)),
        emb_dropout_prob=float(get("emb_dropout_prob", 0.1)),
        skip_connection=bool(get("skip_connection", False)),
    )
    model.set_min_idx(src_min_idx=int(mapping.get("src_min_idx", 1)), dst_min_idx=int(mapping["dst_min_idx"]))
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(args.device)


def precompute_last_update_times(neighbor_sampler, node_ids, eval_time):
    out = np.full(len(node_ids), -100000.0, dtype=np.float32)
    if hasattr(neighbor_sampler, "nodes_neighbor_times"):
        for idx, node_id in enumerate(node_ids):
            if int(node_id) >= len(neighbor_sampler.nodes_neighbor_times):
                continue
            times = neighbor_sampler.nodes_neighbor_times[int(node_id)]
            pos = np.searchsorted(times, float(eval_time))
            if pos > 0:
                out[idx] = float(times[pos - 1])
        return out
    _, _, times = neighbor_sampler.get_historical_neighbors_left(
        node_ids=np.asarray(node_ids, dtype=np.int64),
        node_interact_times=np.full(len(node_ids), float(eval_time), dtype=np.float64),
        num_neighbors=1,
    )
    mask = times.reshape(-1) > 0
    out[mask] = times.reshape(-1)[mask]
    return out


def score_users(model, neighbor_sampler, craft_src_ids, eval_time, target_raw_ids, target_last_times, args):
    batch_size = len(craft_src_ids)
    src_times = np.full(batch_size, float(eval_time), dtype=np.float64)
    src_seq, _, src_seq_times = neighbor_sampler.get_historical_neighbors_left(
        node_ids=np.asarray(craft_src_ids, dtype=np.int64),
        node_interact_times=src_times,
        num_neighbors=args.num_neighbors,
    )
    neighbor_num = (src_seq != 0).sum(axis=1)

    src_seq_t = torch.from_numpy(src_seq).to(args.device) - int(args.dst_min_idx) + 1
    src_seq_t[src_seq_t < 0] = 0
    src_seq_times_t = torch.from_numpy(src_seq_times).to(args.device)
    neighbor_num_t = torch.from_numpy(neighbor_num).to(args.device)
    cur_times_t = torch.from_numpy(src_times).to(args.device)

    scores = np.empty((batch_size, len(target_raw_ids)), dtype=np.float32)
    amp_dtype = torch.bfloat16 if args.amp_dtype in {"bf16", "bfloat16"} else torch.float16
    use_amp = args.device.startswith("cuda") and args.amp
    for start in range(0, len(target_raw_ids), args.candidate_batch_size):
        end = min(start + args.candidate_batch_size, len(target_raw_ids))
        cand = target_raw_ids[start:end]
        cand_norm = cand - int(args.dst_min_idx) + 1
        test_dst = np.broadcast_to(cand_norm, (batch_size, len(cand))).copy()
        dst_last = np.broadcast_to(target_last_times[start:end], (batch_size, len(cand))).copy()
        test_dst_t = torch.from_numpy(test_dst).to(args.device)
        dst_last_t = torch.from_numpy(dst_last).to(args.device)
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=use_amp, dtype=amp_dtype):
            logits = model.forward(
                src_neighb_seq=src_seq_t,
                src_neighb_seq_len=neighbor_num_t.clone(),
                neighbors_interact_times=src_seq_times_t,
                cur_times=cur_times_t,
                test_dst=test_dst_t,
                dst_last_update_times=dst_last_t,
            ).squeeze(-1)
        scores[:, start:end] = logits.detach().float().cpu().numpy()
    return scores


def evaluate_horizon(model, mapping, dat_tgn, train_data, args, neighbor_sampler=None, horizon=1):
    task = mapping["task"]
    eval_time = int(dat_tgn["train_until"]) + int(horizon)
    eval_year = int(dat_tgn["year_base"]) + int(eval_time)
    target_count = int(mapping["target_count"])
    raw_to_craft = mapping["raw_user_to_craft"]
    target_raw_ids = int(mapping["dst_min_idx"]) + np.arange(target_count, dtype=np.int64)

    records = []
    for uid in dat_tgn["eval_users"]:
        past_targets = set(dat_tgn["past_targets"].get(uid, set()))
        if task == "company":
            raw_labels = dat_tgn["future_companies"].get(uid, {}).get(eval_time, set())
            labels = sorted(
                c for c in (local_company_id(x, dat_tgn["user_id_offset"]) for x in raw_labels)
                if 0 <= c < target_count
            )
            if args.company_label_mode == "new_only":
                labels = [c for c in labels if c not in past_targets]
        else:
            raw_labels = dat_tgn["future_jobs"].get(uid, {}).get(eval_time, set())
            labels = sorted(int(x) for x in raw_labels if 0 <= int(x) < target_count)
            if args.role_label_mode == "new_only":
                labels = [j for j in labels if j not in past_targets]
        if labels and uid in raw_to_craft:
            records.append((int(uid), int(raw_to_craft[uid]), labels, past_targets))

    if not records:
        return {
            "task": task, "horizon": int(horizon), "eval_year": eval_year,
            "mrr": 0.0, "mrr_pct": 0.0, "acc1": 0.0, "acc5": 0.0, "acc10": 0.0,
            "labels": 0, "eval_users_with_labels": 0,
        }

    if neighbor_sampler is None:
        neighbor_sampler = get_neighbor_sampler(
            data=train_data,
            sample_neighbor_strategy=args.sample_neighbor_strategy,
            time_scaling_factor=args.time_scaling_factor,
            seed=1,
        )
    args.dst_min_idx = int(mapping["dst_min_idx"])
    target_last_times = precompute_last_update_times(neighbor_sampler, target_raw_ids, eval_time)

    ranks = []
    model.eval()
    for start in tqdm(range(0, len(records), args.user_batch_size), desc=f"rank M={horizon}", ncols=100):
        batch = records[start:start + args.user_batch_size]
        craft_src_ids = [x[1] for x in batch]
        batch_scores = score_users(model, neighbor_sampler, craft_src_ids, eval_time, target_raw_ids, target_last_times, args)
        for row, (uid, _, labels, past_targets) in enumerate(batch):
            label_set = set(labels)
            for label in labels:
                if task == "company" and args.filter_company_history_candidates:
                    filtered = set(past_targets) | (label_set - {label})
                else:
                    filtered = label_set - {label}
                ranks.append(filtered_rank(batch_scores[row], label, filtered))

    ms = metric_summary(ranks)
    return {
        "task": task,
        "horizon": int(horizon),
        "eval_year": eval_year,
        "mrr": round(ms["mrr"], 6),
        "mrr_pct": round(ms["mrr"] * 100.0, 4),
        "acc1": round(ms["acc1"], 4),
        "acc5": round(ms["acc5"], 4),
        "acc10": round(ms["acc10"], 4),
        "labels": int(len(ranks)),
        "eval_users_with_labels": int(len(records)),
    }


def write_outputs(rows, args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.dataset_name}_fullrank_metrics"
    fields = ["task", "horizon", "eval_year", "mrr", "mrr_pct", "acc1", "acc5", "acc10", "labels", "eval_users_with_labels"]
    with (out_dir / f"{stem}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    payload = {"method": "CRAFT", "dataset_name": args.dataset_name, "rows": rows, "args": vars(args)}
    with (out_dir / f"{stem}.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    vals = lambda key: " & ".join(f"{row[key]:.4f}" if isinstance(row[key], float) else str(row[key]) for row in rows)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"CRAFT & {vals('mrr_pct')} & {vals('acc1')} & {vals('acc5')} & {vals('acc10')} \\\\")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", required=True)
    parser.add_argument("--data-dir", default=os.environ.get("DAT_TGN_DATA_DIR", "/path/to/processed_dataset"))
    parser.add_argument("--eval-source", choices=["test", "validation", "train_year"], default="test")
    parser.add_argument("--eval-time", type=int, default=None)
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument(
        "--company-label-mode",
        choices=["all", "new_only"],
        default="all",
        help="For company evaluation, 'new_only' drops labels already present in the user's history.",
    )
    parser.add_argument(
        "--role-label-mode",
        choices=["all", "new_only"],
        default="all",
        help="For role/job evaluation, 'new_only' drops labels already present in the user's history.",
    )
    parser.add_argument(
        "--filter-company-history-candidates",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Filter companies already seen in a user's history from company ranking candidates.",
    )
    parser.add_argument("--test-user-limit", type=int, default=int(os.environ.get("DAT_TGN_TEST_USER_LIMIT", "50000") or 50000))
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_neighbors", type=int, default=30)
    parser.add_argument("--embedding_size", type=int, default=64)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--num_heads", type=int, default=2)
    parser.add_argument("--hidden_dropout", type=float, default=0.1)
    parser.add_argument("--attn_dropout_prob", type=float, default=0.1)
    parser.add_argument("--emb_dropout_prob", type=float, default=0.1)
    parser.add_argument("--hidden_act", default="gelu")
    parser.add_argument("--layer_norm_eps", type=float, default=1e-12)
    parser.add_argument("--initializer_range", type=float, default=0.02)
    parser.add_argument("--loss", default="BPR")
    parser.add_argument("--use_pos", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--input_cat_time_intervals", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--output_cat_time_intervals", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output_cat_repeat_times", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--num_output_layer", type=int, default=2)
    parser.add_argument("--skip_connection", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--sample_neighbor_strategy", choices=["uniform", "recent", "time_interval_aware"], default="recent")
    parser.add_argument("--time_scaling_factor", type=float, default=1e-6)
    parser.add_argument("--user-batch-size", type=int, default=8)
    parser.add_argument("--candidate-batch-size", type=int, default=2048)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--amp-dtype", choices=["float16", "bf16", "bfloat16"], default="float16")
    parser.add_argument("--out-dir", default="dat_tgn_craft_results")
    args = parser.parse_args()
    args.device = f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu >= 0 else "cpu"

    mapping = load_mapping(args.dataset_name)
    train_data = load_craft_processed(args.dataset_name)
    ckpt_path = Path(args.checkpoint) if args.checkpoint else checkpoint_path(args.dataset_name, args.seed)
    checkpoint = load_checkpoint(ckpt_path, map_location="cpu")
    model = build_craft_model(mapping, args, checkpoint)
    dat_tgn = load_dat_tgn_eval(args.data_dir, mapping, args.test_user_limit, args.eval_source, args.eval_time)

    row = evaluate_horizon(model, mapping, dat_tgn, train_data, args, horizon=args.horizon)
    write_outputs([row], args)


if __name__ == "__main__":
    main()
