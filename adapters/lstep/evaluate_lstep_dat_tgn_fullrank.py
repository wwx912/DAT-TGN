#!/usr/bin/env python3
"""Evaluate a trained L-STEP checkpoint with DAT_TGN full-candidate ranking."""

import argparse
import csv
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

from models.LSTEP import LSTEP
from models.modules import MergeLayer
from utils.DataLoader import Data
from utils.utils import get_neighbor_sampler


def numpy_pickle_compat():
    sys.modules.setdefault("numpy._core", np.core)
    sys.modules.setdefault("numpy._core.multiarray", np.core.multiarray)


def load_json(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def model_paths(args):
    model_tag = f"{args.model_name}{args.ablation}"
    run_name = f"{model_tag}_seed{args.seed}"
    folder = Path("saved_models") / model_tag / args.dataset_name / run_name
    return folder, folder / f"{run_name}.pkl", folder / f"{model_tag}_pe_seed{args.seed}.pkl"


def load_lstep_processed(dataset_name):
    graph_df = pd.read_csv(f"./processed_data/{dataset_name}/ml_{dataset_name}.csv")
    edge_raw_features = np.load(f"./processed_data/{dataset_name}/ml_{dataset_name}.npy")
    node_raw_features = np.load(f"./processed_data/{dataset_name}/ml_{dataset_name}_node.npy")
    data = Data(
        src_node_ids=graph_df.u.values.astype(np.longlong),
        dst_node_ids=graph_df.i.values.astype(np.longlong),
        node_interact_times=graph_df.ts.values.astype(np.float64),
        edge_ids=graph_df.idx.values.astype(np.longlong),
        labels=graph_df.label.values,
    )
    return node_raw_features, edge_raw_features, data


def load_mapping(dataset_name):
    with Path(f"./processed_data/{dataset_name}/dat_tgn_lstep_mapping.pickle").open("rb") as f:
        return pickle.load(f)


def load_dat_tgn_eval(data_dir, mapping, test_user_limit, eval_source="test", eval_time=None):
    numpy_pickle_compat()
    data_dir = Path(data_dir)
    with (data_dir / "train_data.pickle").open("rb") as f:
        train = pickle.load(f)["data"]
    with (data_dir / "test_data.pickle").open("rb") as f:
        test = pickle.load(f)["data"]

    user_cnt, comp_cnt, job_cnt, _, train_job, train_comp, _, train_start, _ = train
    train_until = int(mapping["train_until"])
    raw_to_lstep = mapping["raw_user_to_lstep"]

    histories = {}
    for uid, comps in train_comp.items():
        if int(uid) not in raw_to_lstep:
            continue
        jobs = train_job.get(uid, [])
        starts = train_start.get(uid, [])
        seq = []
        for comp, job, ts in zip(comps, jobs, starts):
            if int(ts) <= train_until:
                c = int(comp) - int(user_cnt) if int(comp) >= int(user_cnt) else int(comp)
                j = int(job)
                if 0 <= c < comp_cnt and 0 <= j < job_cnt:
                    seq.append((c, j, int(ts)))
        if seq:
            histories[int(uid)] = seq

    eval_source = str(eval_source).lower()
    if eval_source in {"test", "test_data", "future"}:
        future_companies, future_jobs, test_user_seed = test
        test_users = [int(uid) for uid, _ in test_user_seed if int(uid) in histories and int(uid) in raw_to_lstep]
    elif eval_source in {"train_year", "validation", "val"}:
        if eval_time is None:
            eval_time = train_until + 1
        eval_time = int(eval_time)
        future_companies = {}
        future_jobs = {}
        users_with_labels = set()
        for uid, comps in train_comp.items():
            uid = int(uid)
            if uid not in histories or uid not in raw_to_lstep:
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
        test_users = sorted(users_with_labels)
    else:
        raise ValueError(f"Unknown eval_source: {eval_source}")

    if test_user_limit > 0:
        test_users = test_users[:test_user_limit]
    return {
        "histories": histories,
        "future_companies": future_companies,
        "future_jobs": future_jobs,
        "test_users": test_users,
        "user_id_offset": int(user_cnt),
        "comp_cnt": int(comp_cnt),
        "job_cnt": int(job_cnt),
        "train_until": train_until,
        "year_base": int(mapping.get("year_base", 1970)),
        "eval_source": eval_source,
        "eval_time": int(eval_time) if eval_time is not None else None,
    }


def local_company_id(company_id, user_offset):
    company_id = int(company_id)
    return company_id - user_offset if company_id >= user_offset else company_id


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
    pos = scores[int(label)]
    higher = int(np.sum(scores > pos))
    if filtered:
        ids = np.fromiter((int(x) for x in filtered if 0 <= int(x) < scores.shape[0]), dtype=np.int64)
        if ids.size:
            higher -= int(np.sum(scores[ids] > pos))
    return higher + 1


def make_current_pe(model, final_pe, node_ids, num_fft_batches, chunk_size):
    if final_pe.dim() == 2:
        pe_hist = final_pe.unsqueeze(1)
    else:
        pe_hist = final_pe
    if pe_hist.shape[1] > num_fft_batches:
        pe_hist = torch.clone(pe_hist[:, -num_fft_batches:, :])
    current_pe = torch.clone(pe_hist[:, -1, :])
    node_ids = np.asarray(sorted(set(int(x) for x in node_ids if int(x) > 0)), dtype=np.int64)
    for start in tqdm(range(0, len(node_ids), chunk_size), desc="fourier PE", ncols=100):
        chunk = node_ids[start:start + chunk_size]
        fft_pe = model[0].fourier_transform_pe(chunk, pe_hist, batch_idx=max(num_fft_batches, 1))
        current_pe[torch.from_numpy(chunk)] = fft_pe
    return current_pe


def compute_node_embeddings(model, current_pe, node_ids, eval_time, args):
    embs = []
    node_ids = np.asarray(node_ids, dtype=np.int64)
    with torch.no_grad():
        for start in tqdm(range(0, len(node_ids), args.embedding_batch_size), desc="node embeddings", ncols=100):
            chunk = node_ids[start:start + args.embedding_batch_size]
            ts = np.full(len(chunk), float(eval_time), dtype=np.float64)
            emb = model[0].combining_pe_raw_feat(
                pe=current_pe,
                node_ids=chunk,
                node_interact_times=ts,
                num_neighbors=args.num_neighbors,
                time_gap=args.time_gap,
            )
            embs.append(emb.detach().cpu())
    return torch.cat(embs, dim=0)


def score_pairs(link_predictor, src_emb, target_emb, args):
    device = next(link_predictor.parameters()).device
    src_emb = src_emb.to(device)
    target_emb = target_emb.to(device)
    out = torch.empty((src_emb.shape[0], target_emb.shape[0]), dtype=torch.float32)
    use_amp = device.type == "cuda" and args.amp
    amp_dtype = torch.bfloat16 if args.amp_dtype in {"bf16", "bfloat16"} else torch.float16
    with torch.no_grad():
        for start in range(0, target_emb.shape[0], args.candidate_batch_size):
            cand = target_emb[start:start + args.candidate_batch_size]
            bsz, csz = src_emb.shape[0], cand.shape[0]
            s = src_emb[:, None, :].expand(bsz, csz, -1).reshape(-1, src_emb.shape[1])
            d = cand[None, :, :].expand(bsz, csz, -1).reshape(-1, cand.shape[1])
            with torch.cuda.amp.autocast(enabled=use_amp, dtype=amp_dtype):
                logits = link_predictor(s, d).view(bsz, csz)
            out[:, start:start + csz] = logits.detach().float().cpu()
    return out.numpy()


def build_model(args, node_raw_features, edge_raw_features, train_data):
    neighbor_sampler = get_neighbor_sampler(
        data=train_data,
        sample_neighbor_strategy=args.sample_neighbor_strategy,
        time_scaling_factor=args.time_scaling_factor,
        seed=1,
    )
    dynamic_backbone = LSTEP(
        node_raw_features=node_raw_features,
        edge_raw_features=edge_raw_features,
        neighbor_sampler=neighbor_sampler,
        full_neighbor_sampler=neighbor_sampler,
        pe_dim=args.position_feat_dim,
        num_neighbors=args.num_neighbors,
        time_feat_dim=args.time_feat_dim,
        num_fft_batches=args.num_fft_batches,
        dropout=args.dropout,
        weighted_sum=args.ablation == "weighted_sum",
        concat_pe=False,
        device=args.device,
    )
    link_predictor = MergeLayer(
        input_dim1=node_raw_features.shape[1],
        input_dim2=node_raw_features.shape[1],
        hidden_dim=node_raw_features.shape[1],
        output_dim=1,
    )
    return nn.Sequential(dynamic_backbone, link_predictor).to(args.device)


def evaluate_horizon(model, final_pe, mapping, dat_tgn, horizon, args):
    task = mapping["task"]
    eval_time = int(dat_tgn["train_until"]) + int(horizon)
    eval_year = int(dat_tgn["year_base"]) + int(eval_time)
    target_count = int(mapping["target_count"])
    target_offset = int(mapping["target_offset"])
    raw_to_lstep = mapping["raw_user_to_lstep"]
    target_lstep_ids = target_offset + np.arange(target_count, dtype=np.int64) + 1

    records = []
    source_lstep_ids = []
    for uid in dat_tgn["test_users"]:
        if task == "company":
            raw_labels = dat_tgn["future_companies"].get(uid, {}).get(eval_time, set())
            labels = sorted(
                c for c in (local_company_id(x, dat_tgn["user_id_offset"]) for x in raw_labels)
                if 0 <= c < target_count
            )
        else:
            raw_labels = dat_tgn["future_jobs"].get(uid, {}).get(eval_time, set())
            labels = sorted(int(x) for x in raw_labels if 0 <= int(x) < target_count)
        if not labels:
            continue
        lstep_uid = int(raw_to_lstep[int(uid)])
        source_lstep_ids.append(lstep_uid)
        past_companies = {int(c) for c, _, _ in dat_tgn["histories"][uid]}
        records.append((int(uid), lstep_uid, labels, past_companies))

    if not records:
        return {
            "task": task, "horizon": int(horizon), "eval_year": eval_year,
            "mrr": 0.0, "mrr_pct": 0.0, "acc1": 0.0, "acc5": 0.0, "acc10": 0.0,
            "labels": 0, "eval_users_with_labels": 0,
        }

    pe_nodes = list(source_lstep_ids) + target_lstep_ids.tolist()
    current_pe = make_current_pe(model, final_pe, pe_nodes, args.num_fft_batches, args.pe_node_chunk_size)
    source_emb = compute_node_embeddings(model, current_pe, source_lstep_ids, eval_time, args)
    target_emb = compute_node_embeddings(model, current_pe, target_lstep_ids, eval_time, args)

    ranks = []
    for start in tqdm(range(0, len(records), args.user_batch_size), desc=f"rank M={horizon}", ncols=100):
        end = min(start + args.user_batch_size, len(records))
        scores = score_pairs(model[1], source_emb[start:end], target_emb, args)
        for row, (uid, _, labels, past_companies) in enumerate(records[start:end]):
            label_set = set(labels)
            for label in labels:
                if task == "company":
                    filtered = set(past_companies)
                    filtered.update(x for x in label_set if x != label)
                else:
                    filtered = {x for x in label_set if x != label}
                ranks.append(filtered_rank(scores[row], label, filtered))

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


def write_outputs(rows, out_dir, dataset_name):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{dataset_name}_fullrank_metrics.csv"
    json_path = out_dir / f"{dataset_name}_fullrank_metrics.json"
    fields = ["task", "horizon", "eval_year", "mrr", "mrr_pct", "acc1", "acc5", "acc10", "labels", "eval_users_with_labels"]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    def vals(name):
        return " & ".join(f"{row[name]:.2f}" for row in rows)

    latex_row = f"L-STEP & {vals('mrr_pct')} & {vals('acc1')} & {vals('acc5')} & {vals('acc10')} \\\\"
    print(f"saved csv: {csv_path}")
    print(f"saved json: {json_path}")
    print("latex row:")
    print(latex_row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=os.environ.get("DAT_TGN_DATA_DIR", "/path/to/processed_dataset"))
    parser.add_argument("--dataset_name", required=True)
    parser.add_argument("--model_name", default="LSTEP")
    parser.add_argument("--ablation", default="node_edge_feat")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--horizons", nargs="+", type=int, default=[1])
    parser.add_argument("--test-user-limit", type=int, default=int(os.environ.get("DAT_TGN_TEST_USER_LIMIT", "50000") or 50000))
    parser.add_argument("--eval-source", choices=["test", "validation", "train_year"], default="test")
    parser.add_argument(
        "--eval-time",
        type=int,
        default=None,
        help="Relative DAT_TGN time id for validation labels, e.g. 43 for year 2013. "
             "Used only with --eval-source validation/train_year.",
    )
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--num_neighbors", type=int, default=10)
    parser.add_argument("--num_fft_batches", type=int, default=10)
    parser.add_argument("--time_gap", type=int, default=5)
    parser.add_argument("--time_feat_dim", type=int, default=100)
    parser.add_argument("--position_feat_dim", type=int, default=172)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--sample_neighbor_strategy", choices=["uniform", "recent", "time_interval_aware"], default="recent")
    parser.add_argument("--time_scaling_factor", type=float, default=1e-6)
    parser.add_argument("--embedding-batch-size", type=int, default=1024)
    parser.add_argument("--user-batch-size", type=int, default=32)
    parser.add_argument("--candidate-batch-size", type=int, default=2048)
    parser.add_argument("--pe-node-chunk-size", type=int, default=8192)
    parser.add_argument("--out-dir", default="dat_tgn_lstep_results")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--amp-dtype", choices=["float16", "bf16", "bfloat16"], default="float16")
    args = parser.parse_args()

    args.device = f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu >= 0 else "cpu"
    folder, ckpt_path, pe_path = model_paths(args)
    config_path = folder / "official_train_config.json"
    if config_path.exists():
        cfg = load_json(config_path)
        for key in ["num_neighbors", "num_fft_batches", "time_gap", "time_feat_dim", "position_feat_dim",
                    "dropout", "sample_neighbor_strategy", "time_scaling_factor"]:
            if key in cfg:
                setattr(args, key, cfg[key])

    mapping = load_mapping(args.dataset_name)
    dat_tgn = load_dat_tgn_eval(args.data_dir, mapping, args.test_user_limit, args.eval_source, args.eval_time)
    node_raw_features, edge_raw_features, train_data = load_lstep_processed(args.dataset_name)
    model = build_model(args, node_raw_features, edge_raw_features, train_data)
    model.load_state_dict(torch.load(ckpt_path, map_location=args.device))
    model.eval()
    final_pe = torch.load(pe_path, map_location=args.device)
    if final_pe.dim() == 2:
        final_pe = final_pe.unsqueeze(1)
    final_pe = final_pe.to(args.device, dtype=torch.float32)

    print(json.dumps({
        "dataset_name": args.dataset_name,
        "task": mapping["task"],
        "device": args.device,
        "checkpoint": str(ckpt_path),
        "pe": str(pe_path),
        "test_user_limit": args.test_user_limit,
        "eval_users": len(dat_tgn["test_users"]),
        "eval_source": args.eval_source,
        "eval_time": dat_tgn.get("eval_time"),
        "target_count": mapping["target_count"],
        "horizons": args.horizons,
        "num_neighbors": args.num_neighbors,
        "num_fft_batches": args.num_fft_batches,
        "time_gap": args.time_gap,
    }, indent=2))

    rows = []
    for horizon in args.horizons:
        row = evaluate_horizon(model, final_pe, mapping, dat_tgn, horizon, args)
        rows.append(row)
        print(json.dumps(row, indent=2))

    write_outputs(rows, args.out_dir, args.dataset_name)


if __name__ == "__main__":
    main()
