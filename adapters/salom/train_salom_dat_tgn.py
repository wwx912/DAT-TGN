#!/usr/bin/env python3
"""Train SALoM/Liquid on DAT_TGN fixed splits and evaluate full-candidate ranking."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
import pickle
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

try:
    import torch
    import torch.nn as nn
    TORCH_IMPORT_ERROR = None
except ModuleNotFoundError as exc:
    torch = None
    nn = None
    TORCH_IMPORT_ERROR = exc


def install_salom_imports(salom_root: Path) -> SimpleNamespace:
    salom_root = salom_root.resolve()
    if str(salom_root) not in sys.path:
        sys.path.insert(0, str(salom_root))
    return SimpleNamespace(
        Data=importlib.import_module("utils.DataLoader").Data,
        get_idx_data_loader=importlib.import_module("utils.DataLoader").get_idx_data_loader,
        get_neighbor_sampler=importlib.import_module("utils.utils").get_neighbor_sampler,
        set_random_seed=importlib.import_module("utils.utils").set_random_seed,
        create_optimizer=importlib.import_module("utils.utils").create_optimizer,
        Liquid=importlib.import_module("models.Liquid").Liquid,
        compute_src_dst_node_time_shifts=importlib.import_module("models.Liquid").compute_src_dst_node_time_shifts,
        MergeLayer=importlib.import_module("models.modules").MergeLayer,
    )


def check_cuda_arch_compat(device: str) -> None:
    if torch is None or not str(device).startswith("cuda") or not torch.cuda.is_available():
        return
    device_idx = torch.cuda.current_device()
    if ":" in str(device):
        try:
            device_idx = int(str(device).split(":", 1)[1])
        except ValueError:
            device_idx = torch.cuda.current_device()
    capability = torch.cuda.get_device_capability(device_idx)
    arch_list = set(torch.cuda.get_arch_list())
    if capability >= (12, 0) and "sm_120" not in arch_list:
        raise RuntimeError(
            "This GPU is Blackwell compute capability sm_120, but the installed PyTorch wheel "
            f"does not include sm_120 CUDA kernels. Current torch={torch.__version__}, "
            f"cuda={torch.version.cuda}, arch_list={sorted(arch_list)}. Reinstall PyTorch in "
            "the salom environment with a CUDA 12.8+ wheel, e.g. "
            "`python -m pip install --force-reinstall --no-cache-dir torch==2.9.0 "
            "--index-url https://download.pytorch.org/whl/cu128`."
        )


def numpy_pickle_compat() -> None:
    try:
        numpy_core = importlib.import_module("numpy._core")
        numpy_core_multiarray = importlib.import_module("numpy._core.multiarray")
    except ImportError:
        numpy_core = np.core
        numpy_core_multiarray = np.core.multiarray
    sys.modules.setdefault("numpy._core", numpy_core)
    sys.modules.setdefault("numpy._core.multiarray", numpy_core_multiarray)


def processed_dir(args: argparse.Namespace, dataset_name: str | None = None) -> Path:
    return Path(args.salom_root) / "processed_data" / (dataset_name or args.dataset_name)


def load_salom_processed(args: argparse.Namespace, salom: SimpleNamespace, dataset_name: str | None = None):
    name = dataset_name or args.dataset_name
    data_dir = processed_dir(args, name)
    graph_df = pd.read_csv(data_dir / f"ml_{name}.csv")
    edge_raw_features = np.load(data_dir / f"ml_{name}.npy")
    node_raw_features = np.load(data_dir / f"ml_{name}_node.npy")

    feat_dim = int(args.raw_feat_dim)
    if node_raw_features.shape[1] < feat_dim:
        node_raw_features = np.concatenate(
            [node_raw_features, np.zeros((node_raw_features.shape[0], feat_dim - node_raw_features.shape[1]))],
            axis=1,
        )
    if edge_raw_features.shape[1] < feat_dim:
        edge_raw_features = np.concatenate(
            [edge_raw_features, np.zeros((edge_raw_features.shape[0], feat_dim - edge_raw_features.shape[1]))],
            axis=1,
        )

    data = salom.Data(
        src_node_ids=graph_df.u.values.astype(np.longlong),
        dst_node_ids=graph_df.i.values.astype(np.longlong),
        node_interact_times=graph_df.ts.values.astype(np.float64),
        edge_ids=graph_df.idx.values.astype(np.longlong),
        labels=graph_df.label.values,
    )
    return data, node_raw_features.astype(np.float32), edge_raw_features.astype(np.float32)


def load_mapping(args: argparse.Namespace, dataset_name: str | None = None) -> dict[str, Any]:
    with (processed_dir(args, dataset_name) / "dat_tgn_salom_mapping.pickle").open("rb") as f:
        return pickle.load(f)


def local_company_id(company_id: int, user_offset: int) -> int:
    company_id = int(company_id)
    return company_id - user_offset if company_id >= user_offset else company_id


def load_dat_tgn_eval(
    data_dir: str | os.PathLike[str],
    mapping: dict[str, Any],
    user_limit: int,
    eval_source: str = "test",
    eval_time: int | None = None,
) -> dict[str, Any]:
    numpy_pickle_compat()
    data_path = Path(data_dir)
    with (data_path / "train_data.pickle").open("rb") as f:
        train = pickle.load(f)["data"]
    with (data_path / "test_data.pickle").open("rb") as f:
        test = pickle.load(f)["data"]

    user_cnt, comp_cnt, role_cnt, _time_cnt, train_role, train_comp, _train_dur, train_start, _ = train
    train_until = int(mapping["train_until"])
    raw_to_salom = mapping["raw_user_to_salom"]

    histories: dict[int, list[tuple[int, int, int]]] = {}
    past_targets: dict[int, set[int]] = {}
    task = str(mapping["task"])
    for uid, comps in train_comp.items():
        uid = int(uid)
        if uid not in raw_to_salom:
            continue
        roles = train_role.get(uid, [])
        starts = train_start.get(uid, [])
        seq: list[tuple[int, int, int]] = []
        targets: set[int] = set()
        for comp, role, ts in zip(comps, roles, starts):
            if int(ts) <= train_until:
                c = local_company_id(int(comp), int(user_cnt))
                r = int(role)
                if 0 <= c < int(comp_cnt) and 0 <= r < int(role_cnt):
                    seq.append((c, r, int(ts)))
                    targets.add(c if task == "company" else r)
        if seq:
            histories[uid] = seq
            past_targets[uid] = targets

    eval_source = str(eval_source).lower()
    if eval_source in {"test", "test_data", "future"}:
        future_companies, future_roles, test_user_seed = test
        eval_users = [int(uid) for uid, _ in test_user_seed if int(uid) in histories and int(uid) in raw_to_salom]
    elif eval_source in {"train_year", "validation", "val"}:
        if eval_time is None:
            eval_time = train_until + 1
        eval_time = int(eval_time)
        future_companies = {}
        future_roles = {}
        users_with_labels: set[int] = set()
        for uid, comps in train_comp.items():
            uid = int(uid)
            if uid not in histories or uid not in raw_to_salom:
                continue
            roles = train_role.get(uid, [])
            starts = train_start.get(uid, [])
            comp_labels: set[int] = set()
            role_labels: set[int] = set()
            for comp, role, ts in zip(comps, roles, starts):
                if int(ts) == eval_time:
                    c = local_company_id(int(comp), int(user_cnt))
                    r = int(role)
                    if 0 <= c < int(comp_cnt):
                        comp_labels.add(int(comp))
                    if 0 <= r < int(role_cnt):
                        role_labels.add(r)
            if comp_labels or role_labels:
                users_with_labels.add(uid)
                if comp_labels:
                    future_companies[uid] = {eval_time: comp_labels}
                if role_labels:
                    future_roles[uid] = {eval_time: role_labels}
        eval_users = sorted(users_with_labels)
    else:
        raise ValueError(f"Unknown eval_source: {eval_source}")

    if int(user_limit) > 0:
        eval_users = eval_users[: int(user_limit)]

    return {
        "histories": histories,
        "past_targets": past_targets,
        "future_companies": future_companies,
        "future_roles": future_roles,
        "eval_users": eval_users,
        "user_id_offset": int(user_cnt),
        "comp_cnt": int(comp_cnt),
        "role_cnt": int(role_cnt),
        "train_until": int(train_until),
        "year_base": int(mapping.get("year_base", 1970)),
        "eval_source": eval_source,
        "eval_time": int(eval_time) if eval_time is not None else None,
    }


def build_model(
    args: argparse.Namespace,
    salom: SimpleNamespace,
    data,
    node_raw_features: np.ndarray,
    edge_raw_features: np.ndarray,
    neighbor_sampler,
):
    src_mean, src_std, dst_mean, dst_std = salom.compute_src_dst_node_time_shifts(
        data.src_node_ids,
        data.dst_node_ids,
        data.node_interact_times,
    )
    src_std = float(src_std) if float(src_std) > 0 else 1.0
    dst_std = float(dst_std) if float(dst_std) > 0 else 1.0
    dynamic_backbone = salom.Liquid(
        node_raw_features=node_raw_features,
        edge_raw_features=edge_raw_features,
        neighbor_sampler=neighbor_sampler,
        time_feat_dim=int(args.time_feat_dim),
        model_name="Liquid",
        num_layers=int(args.num_layers),
        num_heads=int(args.num_heads),
        dropout=float(args.dropout),
        src_node_mean_time_shift=float(src_mean),
        src_node_std_time_shift=src_std,
        dst_node_mean_time_shift_dst=float(dst_mean),
        dst_node_std_time_shift=dst_std,
        max_input_sequence_length=int(args.max_input_sequence_length),
        device=args.device,
    )
    link_predictor = salom.MergeLayer(
        input_dim1=node_raw_features.shape[1],
        input_dim2=node_raw_features.shape[1],
        hidden_dim=node_raw_features.shape[1],
        output_dim=1,
    )
    return nn.Sequential(dynamic_backbone, link_predictor).to(args.device)


def sample_negative_dst(rng: np.random.Generator, pos_dst: np.ndarray, dst_min_idx: int, target_count: int) -> np.ndarray:
    neg = rng.integers(dst_min_idx, dst_min_idx + target_count, size=len(pos_dst), dtype=np.int64)
    mask = neg == pos_dst
    while mask.any():
        neg[mask] = rng.integers(dst_min_idx, dst_min_idx + target_count, size=int(mask.sum()), dtype=np.int64)
        mask = neg == pos_dst
    return neg


def ensure_tensor_loss(value: Any, device: str) -> torch.Tensor:
    if torch.is_tensor(value):
        return value.to(device)
    return torch.tensor(float(value), dtype=torch.float32, device=device)


def train_epoch(
    model,
    data,
    train_loader,
    optimizer,
    loss_func,
    rng: np.random.Generator,
    mapping: dict[str, Any],
    args: argparse.Namespace,
) -> float:
    model.train()
    model[0].memory_bank.__init_memory_bank__()
    losses: list[float] = []
    iterator = tqdm(train_loader, desc="train", ncols=100)

    for batch_indices in iterator:
        idx = batch_indices.numpy()
        batch_src = data.src_node_ids[idx]
        batch_dst = data.dst_node_ids[idx]
        batch_times = data.node_interact_times[idx]
        batch_edges = data.edge_ids[idx]
        neg_dst = sample_negative_dst(
            rng,
            batch_dst,
            int(mapping["dst_min_idx"]),
            int(mapping["target_count"]),
        )

        optimizer.zero_grad(set_to_none=True)
        neg_src_emb, neg_dst_emb, neg_extra = model[0].compute_src_dst_node_temporal_embeddings(
            src_node_ids=batch_src,
            dst_node_ids=neg_dst,
            node_interact_times=batch_times,
            edge_ids=None,
            edges_are_positive=False,
            num_neighbors=int(args.num_neighbors),
        )
        src_emb, dst_emb, pos_extra = model[0].compute_src_dst_node_temporal_embeddings(
            src_node_ids=batch_src,
            dst_node_ids=batch_dst,
            node_interact_times=batch_times,
            edge_ids=batch_edges,
            edges_are_positive=True,
            num_neighbors=int(args.num_neighbors),
        )

        pos_logits = model[1](input_1=src_emb, input_2=dst_emb).squeeze(dim=-1)
        neg_logits = model[1](input_1=neg_src_emb, input_2=neg_dst_emb).squeeze(dim=-1)
        logits = torch.cat([pos_logits, neg_logits], dim=0)
        labels = torch.cat([torch.ones_like(pos_logits), torch.zeros_like(neg_logits)], dim=0)
        loss = loss_func(input=logits.sigmoid(), target=labels)
        loss = loss + ensure_tensor_loss(pos_extra, args.device) + ensure_tensor_loss(neg_extra, args.device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
        optimizer.step()
        model[0].memory_bank.detach_memory_bank()

        losses.append(float(loss.item()))
        iterator.set_postfix(loss=f"{losses[-1]:.4f}")

    return float(np.mean(losses)) if losses else 0.0


def metric_summary(ranks: list[int]) -> dict[str, float]:
    if not ranks:
        return {"mrr": 0.0, "acc1": 0.0, "acc5": 0.0, "acc10": 0.0}
    arr = np.asarray(ranks, dtype=np.float64)
    return {
        "mrr": float(np.mean(1.0 / arr)),
        "acc1": float(np.mean(arr <= 1) * 100.0),
        "acc5": float(np.mean(arr <= 5) * 100.0),
        "acc10": float(np.mean(arr <= 10) * 100.0),
    }


def filtered_rank(scores: np.ndarray, label: int, filtered: set[int]) -> int:
    pos = scores[int(label)]
    higher = int(np.sum(scores > pos))
    if filtered:
        ids = np.fromiter((int(x) for x in filtered if 0 <= int(x) < scores.shape[0]), dtype=np.int64)
        if ids.size:
            higher -= int(np.sum(scores[ids] > pos))
    return higher + 1


def score_one_user(
    model,
    src_id: int,
    eval_time: int,
    target_raw_ids: np.ndarray,
    args: argparse.Namespace,
) -> np.ndarray:
    scores = np.empty(len(target_raw_ids), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for start in range(0, len(target_raw_ids), int(args.candidate_batch_size)):
            end = min(start + int(args.candidate_batch_size), len(target_raw_ids))
            dst = target_raw_ids[start:end]
            src = np.full(len(dst), int(src_id), dtype=np.int64)
            times = np.full(len(dst), float(eval_time), dtype=np.float64)
            src_emb, dst_emb, _extra = model[0].compute_src_dst_node_temporal_embeddings(
                src_node_ids=src,
                dst_node_ids=dst,
                node_interact_times=times,
                edge_ids=None,
                edges_are_positive=False,
                num_neighbors=int(args.num_neighbors),
            )
            logits = model[1](input_1=src_emb, input_2=dst_emb).squeeze(dim=-1)
            scores[start:end] = logits.detach().float().cpu().numpy()
    return scores


def evaluate_horizon(model, mapping: dict[str, Any], dat_tgn: dict[str, Any], args: argparse.Namespace, horizon: int = 1) -> dict[str, Any]:
    task = str(mapping["task"])
    eval_time = int(dat_tgn["eval_time"] if dat_tgn.get("eval_time") is not None else int(dat_tgn["train_until"]) + int(horizon))
    eval_year = int(dat_tgn["year_base"]) + int(eval_time)
    target_count = int(mapping["target_count"])
    raw_to_salom = mapping["raw_user_to_salom"]
    target_raw_ids = int(mapping["dst_min_idx"]) + np.arange(target_count, dtype=np.int64)

    records: list[tuple[int, int, list[int], set[int]]] = []
    for uid in dat_tgn["eval_users"]:
        past_targets = set(dat_tgn["past_targets"].get(uid, set()))
        if task == "company":
            raw_labels = dat_tgn["future_companies"].get(uid, {}).get(eval_time, set())
            labels = sorted(
                c for c in (local_company_id(int(x), dat_tgn["user_id_offset"]) for x in raw_labels)
                if 0 <= c < target_count
            )
            if args.company_label_mode == "new_only":
                labels = [c for c in labels if c not in past_targets]
        else:
            raw_labels = dat_tgn["future_roles"].get(uid, {}).get(eval_time, set())
            labels = sorted(int(x) for x in raw_labels if 0 <= int(x) < target_count)
            if args.role_label_mode == "new_only":
                labels = [r for r in labels if r not in past_targets]
        if labels and uid in raw_to_salom:
            records.append((int(uid), int(raw_to_salom[uid]), labels, past_targets))

    ranks: list[int] = []
    for uid, salom_src, labels, past_targets in tqdm(records, desc=f"rank {task} M={horizon}", ncols=100):
        scores = score_one_user(model, salom_src, eval_time, target_raw_ids, args)
        label_set = set(labels)
        for label in labels:
            filtered = label_set - {label}
            if task == "company" and args.filter_past_company:
                filtered |= past_targets
            ranks.append(filtered_rank(scores, label, filtered))

    ms = metric_summary(ranks)
    return {
        "method": "SALoM",
        "model": "Liquid",
        "dataset_name": args.dataset_name,
        "task": task,
        "horizon": int(horizon),
        "eval_year": int(eval_year),
        "mrr": round(ms["mrr"], 6),
        "mrr_pct": round(ms["mrr"] * 100.0, 4),
        "acc1": round(ms["acc1"], 4),
        "acc5": round(ms["acc5"], 4),
        "acc10": round(ms["acc10"], 4),
        "labels": int(len(ranks)),
        "eval_users_with_labels": int(len(records)),
        "eval_users_requested": int(len(dat_tgn["eval_users"])),
    }


def model_folder(args: argparse.Namespace, dataset_name: str | None = None) -> tuple[Path, str]:
    run_name = f"SALoM_seed{args.seed}"
    folder = Path(args.salom_root) / "saved_models" / "dat_tgn_salom" / (dataset_name or args.dataset_name) / run_name
    return folder, run_name


def memory_backup(model):
    if hasattr(model[0], "memory_bank"):
        return model[0].memory_bank.backup_memory_bank()
    return None


def save_checkpoint(path: Path, model, args: argparse.Namespace, epoch: int, metric: dict[str, Any] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "memory_bank_backup": memory_backup(model),
            "config": vars(args),
            "epoch": int(epoch),
            "metric": metric,
        },
        path,
    )


def write_result(row: dict[str, Any], args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.dataset_name}_fullrank_metrics"
    csv_path = out_dir / f"{stem}.csv"
    json_path = out_dir / f"{stem}.json"
    fields = [
        "method", "model", "dataset_name", "task", "horizon", "eval_year", "mrr", "mrr_pct",
        "acc1", "acc5", "acc10", "labels", "eval_users_with_labels", "eval_users_requested",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerow(row)
    with json_path.open("w", encoding="utf-8") as f:
        json.dump({"method": "SALoM", "dataset_name": args.dataset_name, "rows": [row], "args": vars(args)}, f, ensure_ascii=False, indent=2)
    print(json.dumps(row, ensure_ascii=False, indent=2))
    print(f"SALoM & {row['mrr_pct']:.4f} & {row['acc1']:.4f} & {row['acc5']:.4f} & {row['acc10']:.4f} \\\\")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-name", "--dataset_name", dest="dataset_name", required=True)
    parser.add_argument("--data-dir", default=os.environ.get("DAT_TGN_DATA_DIR", "/path/to/processed_dataset"))
    parser.add_argument("--salom-root", default=os.environ.get("SALOM_ROOT", "external/SALoM"))
    parser.add_argument("--gpu", type=int, default=int(os.environ.get("DAT_TGN_GPU", "0") or 0))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-epochs", "--num_epochs", dest="num_epochs", type=int, default=30)
    parser.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=512)
    parser.add_argument("--num-neighbors", "--num_neighbors", dest="num_neighbors", type=int, default=20)
    parser.add_argument("--sample-neighbor-strategy", default="recent", choices=["uniform", "recent", "time_interval_aware"])
    parser.add_argument("--time-scaling-factor", type=float, default=1e-6)
    parser.add_argument("--time-feat-dim", type=int, default=100)
    parser.add_argument("--raw-feat-dim", type=int, default=172)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--optimizer", choices=["Adam", "SGD", "RMSprop"], default="Adam")
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--max-input-sequence-length", type=int, default=32)
    parser.add_argument("--early-stop-on-dat_tgn-m1", action="store_true")
    parser.add_argument("--early-stop-eval-source", choices=["test", "validation", "train_year"], default="validation")
    parser.add_argument("--early-stop-eval-time", type=int, default=None)
    parser.add_argument("--early-stop-patience", type=int, default=int(os.environ.get("DAT_TGN_EARLY_STOP_PATIENCE", "6") or 6))
    parser.add_argument("--min-epochs", type=int, default=int(os.environ.get("DAT_TGN_MIN_EPOCHS", "3") or 3))
    parser.add_argument("--early-stop-metric", choices=["mrr", "acc1", "acc5", "acc10"], default="mrr")
    parser.add_argument("--test-user-limit", type=int, default=int(os.environ.get("DAT_TGN_VAL_USER_LIMIT", "50000") or 50000))
    parser.add_argument("--candidate-batch-size", type=int, default=2048)
    parser.add_argument("--company-label-mode", choices=["all", "new_only"], default="all")
    parser.add_argument("--role-label-mode", choices=["all", "new_only"], default="all")
    parser.add_argument("--filter-past-company", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eval-after-training", action="store_true")
    parser.add_argument("--eval-source", choices=["test", "validation", "train_year"], default="test")
    parser.add_argument("--eval-time", type=int, default=None)
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--eval-user-limit", type=int, default=int(os.environ.get("DAT_TGN_TEST_USER_LIMIT", "50000") or 50000))
    parser.add_argument("--out-dir", default="dat_tgn_salom_results_val2013")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if TORCH_IMPORT_ERROR is not None:
        raise ModuleNotFoundError(
            "train_salom_dat_tgn.py needs PyTorch. Activate the server SALoM env first, "
            "for example: conda activate salom"
        ) from TORCH_IMPORT_ERROR

    args.salom_root = str(Path(args.salom_root).resolve())
    args.device = f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu >= 0 else "cpu"
    check_cuda_arch_compat(args.device)
    salom = install_salom_imports(Path(args.salom_root))
    salom.set_random_seed(args.seed)

    mapping = load_mapping(args)
    data, node_raw_features, edge_raw_features = load_salom_processed(args, salom)
    neighbor_sampler = salom.get_neighbor_sampler(
        data=data,
        sample_neighbor_strategy=args.sample_neighbor_strategy,
        time_scaling_factor=args.time_scaling_factor,
        seed=0,
    )
    model = build_model(args, salom, data, node_raw_features, edge_raw_features, neighbor_sampler)

    save_dir, run_name = model_folder(args)
    best_path = save_dir / f"{run_name}.pt"
    last_path = save_dir / f"{run_name}_last.pt"
    summary_path = save_dir / "official_train_summary.json"
    metrics_path = save_dir / "official_earlystop_m1_metrics.jsonl"
    save_dir.mkdir(parents=True, exist_ok=True)

    print(json.dumps({
        "dataset_name": args.dataset_name,
        "task": mapping["task"],
        "device": args.device,
        "num_edges": int(data.num_interactions),
        "num_nodes": int(node_raw_features.shape[0] - 1),
        "target_count": int(mapping["target_count"]),
        "num_epochs": int(args.num_epochs),
        "batch_size": int(args.batch_size),
        "early_stop_on_dat_tgn_m1": bool(args.early_stop_on_dat_tgn_m1),
        "save_dir": str(save_dir),
    }, ensure_ascii=False, indent=2))

    if args.dry_run:
        return

    optimizer = salom.create_optimizer(model, args.optimizer, args.learning_rate, args.weight_decay)
    loss_func = nn.BCELoss()
    rng = np.random.default_rng(args.seed)
    train_loader = salom.get_idx_data_loader(list(range(len(data.src_node_ids))), args.batch_size, shuffle=False)

    early_eval = None
    if args.early_stop_on_dat_tgn_m1:
        dat_tgn_eval = load_dat_tgn_eval(
            args.data_dir,
            mapping,
            args.test_user_limit,
            args.early_stop_eval_source,
            args.early_stop_eval_time,
        )
        early_eval = {
            "dat_tgn": dat_tgn_eval,
            "best_score": -float("inf"),
            "best_epoch": 0,
            "best_metric": None,
            "epochs_without_improvement": 0,
        }
        if metrics_path.exists():
            metrics_path.unlink()

    start_time = time.time()
    epoch_losses: list[float] = []
    for epoch in range(1, int(args.num_epochs) + 1):
        model[0].set_neighbor_sampler(neighbor_sampler)
        loss = train_epoch(model, data, train_loader, optimizer, loss_func, rng, mapping, args)
        epoch_losses.append(loss)
        print(f"epoch={epoch} loss={loss:.6f}")

        current_metric = None
        if early_eval is not None:
            current_metric = evaluate_horizon(model, mapping, early_eval["dat_tgn"], args, horizon=args.horizon)
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"epoch": epoch, "loss": loss, **current_metric}, ensure_ascii=False) + "\n")
            score = float(current_metric[args.early_stop_metric])
            improved = score > float(early_eval["best_score"])
            if improved:
                early_eval["best_score"] = score
                early_eval["best_epoch"] = epoch
                early_eval["best_metric"] = current_metric
                early_eval["epochs_without_improvement"] = 0
                save_checkpoint(best_path, model, args, epoch, current_metric)
            else:
                early_eval["epochs_without_improvement"] += 1
            print(
                f"validation epoch={epoch} {args.early_stop_metric}={score:.6f} "
                f"best_epoch={early_eval['best_epoch']} best={early_eval['best_score']:.6f}"
            )
            if epoch >= int(args.min_epochs) and early_eval["epochs_without_improvement"] >= int(args.early_stop_patience):
                print(f"Early stopping at epoch {epoch}.")
                break

    save_checkpoint(last_path, model, args, len(epoch_losses), None)
    if early_eval is None and epoch_losses:
        save_checkpoint(best_path, model, args, len(epoch_losses), None)

    summary = {
        "dataset_name": args.dataset_name,
        "task": mapping["task"],
        "epochs_ran": int(len(epoch_losses)),
        "losses": epoch_losses,
        "best_epoch": int(early_eval["best_epoch"]) if early_eval is not None else int(len(epoch_losses)),
        "best_metric": early_eval["best_metric"] if early_eval is not None else None,
        "seconds": round(time.time() - start_time, 2),
        "best_path": str(best_path),
        "last_path": str(last_path),
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if args.eval_after_training:
        dat_tgn_test = load_dat_tgn_eval(
            args.data_dir,
            mapping,
            args.eval_user_limit,
            args.eval_source,
            args.eval_time,
        )
        row = evaluate_horizon(model, mapping, dat_tgn_test, args, horizon=args.horizon)
        write_result(row, args)


if __name__ == "__main__":
    main()
