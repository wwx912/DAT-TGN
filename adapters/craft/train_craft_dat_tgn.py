#!/usr/bin/env python3
"""Train CRAFT on a DAT_TGN-aligned split, optionally early-stopping on DAT_TGN M=1."""

import argparse
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from models.CRAFT import CRAFT
from utils.DataLoader import Data, get_idx_data_loader
from utils.utils import create_optimizer, get_neighbor_sampler, get_parameter_sizes, set_random_seed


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
    import pickle
    with Path(f"./data/{dataset_name}/dat_tgn_craft_mapping.pickle").open("rb") as f:
        return pickle.load(f)


def model_folder(dataset_name, seed):
    run_name = f"CRAFT_seed{seed}"
    folder = Path("saved_models") / "dat_tgn_craft" / dataset_name / run_name
    return folder, run_name


def build_model(mapping, args):
    model = CRAFT(
        n_layers=args.num_layers,
        n_heads=args.num_heads,
        hidden_size=args.embedding_size,
        hidden_dropout_prob=args.hidden_dropout,
        attn_dropout_prob=args.attn_dropout_prob,
        hidden_act=args.hidden_act,
        layer_norm_eps=args.layer_norm_eps,
        initializer_range=args.initializer_range,
        n_nodes=int(mapping["target_count"]),
        max_seq_length=args.num_neighbors,
        device=args.device,
        loss_type=args.loss,
        use_pos=args.use_pos,
        input_cat_time_intervals=args.input_cat_time_intervals,
        output_cat_time_intervals=args.output_cat_time_intervals,
        output_cat_repeat_times=args.output_cat_repeat_times,
        num_output_layer=args.num_output_layer,
        emb_dropout_prob=args.emb_dropout_prob,
        skip_connection=args.skip_connection,
    )
    model.set_min_idx(src_min_idx=int(mapping.get("src_min_idx", 1)), dst_min_idx=int(mapping["dst_min_idx"]))
    return model.to(args.device)


def sample_negative_dst(rng, pos_dst, dst_min_idx, target_count):
    neg = rng.integers(dst_min_idx, dst_min_idx + target_count, size=len(pos_dst), dtype=np.int64)
    mask = neg == pos_dst
    while mask.any():
        neg[mask] = rng.integers(dst_min_idx, dst_min_idx + target_count, size=int(mask.sum()), dtype=np.int64)
        mask = neg == pos_dst
    return neg


def last_update_matrix(neighbor_sampler, node_ids_flat, times_flat, rows, cols):
    last_neighbor, _, last_time = neighbor_sampler.get_historical_neighbors_left(
        node_ids=node_ids_flat,
        node_interact_times=times_flat,
        num_neighbors=1,
    )
    last_time = np.asarray(last_time).reshape(rows, cols)
    last_time[np.asarray(last_neighbor).reshape(rows, cols) == 0] = -100000
    return torch.from_numpy(last_time)


def save_checkpoint(path, model, args, epoch, metric=None):
    payload = {
        "model_state_dict": model.state_dict(),
        "config": vars(args),
        "epoch": int(epoch),
        "metric": metric,
    }
    torch.save(payload, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", required=True)
    parser.add_argument("--data-dir", default=os.environ.get("DAT_TGN_DATA_DIR", "/path/to/processed_dataset"))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=512)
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
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--optimizer", choices=["Adam", "SGD", "RMSprop"], default="Adam")
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--sample_neighbor_strategy", choices=["uniform", "recent", "time_interval_aware"], default="recent")
    parser.add_argument("--time_scaling_factor", type=float, default=1e-6)
    parser.add_argument("--shuffle", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use_pos", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--input_cat_time_intervals", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--output_cat_time_intervals", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output_cat_repeat_times", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--num_output_layer", type=int, default=2)
    parser.add_argument("--skip_connection", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--early-stop-on-dat_tgn-m1", action="store_true")
    parser.add_argument("--early-stop-eval-source", choices=["test", "validation", "train_year"], default="validation")
    parser.add_argument("--early-stop-eval-time", type=int, default=None)
    parser.add_argument("--early-stop-patience", type=int, default=int(os.environ.get("DAT_TGN_EARLY_STOP_PATIENCE", "6") or 6))
    parser.add_argument("--min-epochs", type=int, default=int(os.environ.get("DAT_TGN_MIN_EPOCHS", "3") or 3))
    parser.add_argument("--early-stop-metric", choices=["mrr", "acc1", "acc5", "acc10"], default="mrr")
    parser.add_argument(
        "--company-label-mode",
        choices=["all", "new_only"],
        default="all",
        help="For DAT_TGN company early stopping, 'new_only' drops labels already present in the user's history.",
    )
    parser.add_argument(
        "--role-label-mode",
        choices=["all", "new_only"],
        default="all",
        help="For DAT_TGN role/job early stopping, 'new_only' drops labels already present in the user's history.",
    )
    parser.add_argument(
        "--filter-company-history-candidates",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Filter companies already seen in a user's history from company ranking candidates during DAT_TGN early stopping.",
    )
    parser.add_argument("--test-user-limit", type=int, default=int(os.environ.get("DAT_TGN_VAL_USER_LIMIT", "50000") or 50000))
    parser.add_argument("--eval-user-batch-size", type=int, default=8)
    parser.add_argument("--eval-candidate-batch-size", type=int, default=2048)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--amp-dtype", choices=["float16", "bf16", "bfloat16"], default="float16")
    args = parser.parse_args()

    args.device = f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu >= 0 else "cpu"
    set_random_seed(args.seed)

    mapping = load_mapping(args.dataset_name)
    train_data = load_craft_processed(args.dataset_name)
    train_neighbor_sampler = get_neighbor_sampler(
        data=train_data,
        sample_neighbor_strategy=args.sample_neighbor_strategy,
        time_scaling_factor=args.time_scaling_factor,
        seed=0,
    )
    train_loader = get_idx_data_loader(list(range(len(train_data.src_node_ids))), args.batch_size, shuffle=args.shuffle)
    model = build_model(mapping, args)
    optimizer = create_optimizer(model, args.optimizer, args.learning_rate, args.weight_decay)
    rng = np.random.default_rng(args.seed)

    save_dir, run_name = model_folder(args.dataset_name, args.seed)
    save_dir.mkdir(parents=True, exist_ok=True)
    best_path = save_dir / f"{run_name}.pkl"
    last_path = save_dir / f"{run_name}_last.pkl"
    summary_path = save_dir / "official_train_summary.json"
    metrics_path = save_dir / "official_earlystop_m1_metrics.jsonl"

    early_eval = None
    if args.early_stop_on_dat_tgn_m1:
        from evaluate_craft_dat_tgn_fullrank import evaluate_horizon, load_dat_tgn_eval

        dat_tgn_eval = load_dat_tgn_eval(
            args.data_dir,
            mapping,
            args.test_user_limit,
            args.early_stop_eval_source,
            args.early_stop_eval_time,
        )
        eval_args = SimpleNamespace(**vars(args))
        eval_args.user_batch_size = args.eval_user_batch_size
        eval_args.candidate_batch_size = args.eval_candidate_batch_size
        early_eval = {
            "evaluate_horizon": evaluate_horizon,
            "dat_tgn": dat_tgn_eval,
            "args": eval_args,
            "best_score": -float("inf"),
            "best_epoch": 0,
            "epochs_without_improvement": 0,
        }
        if metrics_path.exists():
            metrics_path.unlink()

    print(json.dumps({
        "dataset_name": args.dataset_name,
        "task": mapping["task"],
        "device": args.device,
        "num_edges": int(train_data.num_interactions),
        "target_count": int(mapping["target_count"]),
        "num_epochs": args.num_epochs,
        "batch_size": args.batch_size,
        "num_neighbors": args.num_neighbors,
        "embedding_size": args.embedding_size,
        "early_stop_on_dat_tgn_m1": args.early_stop_on_dat_tgn_m1,
        "parameters": int(get_parameter_sizes(model)),
        "save_dir": str(save_dir),
    }, indent=2))

    start_time = time.time()
    for epoch in range(args.num_epochs):
        model.train()
        losses = []
        loader = tqdm(train_loader, desc=f"epoch {epoch + 1}/{args.num_epochs}", ncols=100)
        for batch_indices in loader:
            idx = batch_indices.numpy()
            batch_src = train_data.src_node_ids[idx]
            batch_dst = train_data.dst_node_ids[idx]
            batch_times = train_data.node_interact_times[idx]

            src_seq, _, src_seq_times = train_neighbor_sampler.get_historical_neighbors_left(
                node_ids=batch_src,
                node_interact_times=batch_times,
                num_neighbors=args.num_neighbors,
            )
            neighbor_num = (src_seq != 0).sum(axis=1)
            if neighbor_num.sum() == 0:
                continue

            neg_dst = sample_negative_dst(
                rng,
                batch_dst,
                int(mapping["dst_min_idx"]),
                int(mapping["target_count"]),
            )
            test_dst = np.stack([batch_dst, neg_dst], axis=1)
            flat_times = np.broadcast_to(batch_times[:, np.newaxis], test_dst.shape).reshape(-1)
            dst_last_update = last_update_matrix(
                train_neighbor_sampler,
                test_dst.reshape(-1),
                flat_times,
                rows=len(test_dst),
                cols=test_dst.shape[1],
            )

            loss, _, _ = model.calculate_loss(
                src_neighb_seq=torch.from_numpy(src_seq),
                src_neighb_seq_len=torch.from_numpy(neighbor_num),
                src_neighb_interact_times=torch.from_numpy(src_seq_times),
                cur_pred_times=torch.from_numpy(batch_times),
                test_dst=torch.from_numpy(test_dst),
                dst_last_update_times=dst_last_update,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
            loader.set_postfix(loss=f"{np.mean(losses):.5f}")

        epoch_metric = None
        if early_eval is not None:
            row = early_eval["evaluate_horizon"](
                model,
                mapping,
                early_eval["dat_tgn"],
                train_data,
                early_eval["args"],
                neighbor_sampler=train_neighbor_sampler,
                horizon=1,
            )
            score = float(row[args.early_stop_metric])
            epoch_metric = row
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"epoch": epoch + 1, **row}, ensure_ascii=False) + "\n")
            improved = score > early_eval["best_score"]
            if improved:
                early_eval["best_score"] = score
                early_eval["best_epoch"] = epoch + 1
                early_eval["epochs_without_improvement"] = 0
                save_checkpoint(best_path, model, args, epoch + 1, row)
            else:
                early_eval["epochs_without_improvement"] += 1
            print(json.dumps({
                "epoch": epoch + 1,
                "train_loss": float(np.mean(losses)) if losses else None,
                "validation": row,
                "best_epoch": early_eval["best_epoch"],
                "best_score": early_eval["best_score"],
                "epochs_without_improvement": early_eval["epochs_without_improvement"],
            }, ensure_ascii=False, indent=2))
            if epoch + 1 >= args.min_epochs and early_eval["epochs_without_improvement"] >= args.early_stop_patience:
                print(f"early stopping at epoch {epoch + 1}")
                break
        else:
            print(json.dumps({
                "epoch": epoch + 1,
                "train_loss": float(np.mean(losses)) if losses else None,
            }, ensure_ascii=False))

        save_checkpoint(last_path, model, args, epoch + 1, epoch_metric)

    if early_eval is None:
        save_checkpoint(best_path, model, args, epoch + 1, None)
        best_epoch = epoch + 1
        best_score = None
    else:
        best_epoch = int(early_eval["best_epoch"])
        best_score = float(early_eval["best_score"])

    summary = {
        "dataset_name": args.dataset_name,
        "best_epoch": best_epoch,
        "best_score": best_score,
        "best_model_path": str(best_path),
        "last_model_path": str(last_path),
        "seconds": round(time.time() - start_time, 2),
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
