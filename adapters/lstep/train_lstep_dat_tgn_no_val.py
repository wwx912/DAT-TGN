#!/usr/bin/env python3
"""Train L-STEP on a DAT_TGN-aligned temporal split.

The script can either train for a fixed number of epochs or select the best
epoch by a DAT_TGN full-candidate validation year such as 2013.
"""

import argparse
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

from models.LSTEP import LSTEP
from models.modules import MergeLayer
from utils.DataLoader import Data, get_idx_data_loader
from utils.PositionalEncoding import LaplacianPE, RandomWalkPE
from utils.metrics import get_link_prediction_metrics
from utils.utils import NegativeEdgeSampler, create_optimizer, get_neighbor_sampler, get_parameter_sizes, set_random_seed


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


def model_folder(args):
    model_tag = f"{args.model_name}{args.ablation}"
    run_name = f"{model_tag}_seed{args.seed}"
    return Path("saved_models") / model_tag / args.dataset_name / run_name, model_tag, run_name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", required=True)
    parser.add_argument("--model_name", default="LSTEP")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--num_neighbors", type=int, default=10)
    parser.add_argument("--num_fft_batches", type=int, default=10)
    parser.add_argument("--time_gap", type=int, default=5)
    parser.add_argument("--time_feat_dim", type=int, default=100)
    parser.add_argument("--position_feat_dim", type=int, default=172)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--optimizer", choices=["Adam", "SGD", "RMSprop"], default="Adam")
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--sample_neighbor_strategy", choices=["uniform", "recent", "time_interval_aware"], default="recent")
    parser.add_argument("--time_scaling_factor", type=float, default=1e-6)
    parser.add_argument("--pe_weight", type=float, default=0.5)
    parser.add_argument("--neg_sample_weight", type=float, default=0.3)
    parser.add_argument("--ablation", default="node_edge_feat",
                        choices=["fourier", "pe_init", "node_edge_feat", "time_gap", "num_neighbors",
                                 "no_pe", "pe_weight", "neg_sample_weight", "num_fft_batches", "weighted_sum"])
    parser.add_argument("--pe_type", choices=["laplacian", "random_walk"], default="laplacian")
    parser.add_argument("--log_metrics", action="store_true")
    parser.add_argument("--early-stop-on-dat_tgn-m1", action="store_true",
                        help="After each epoch, evaluate a DAT_TGN full-rank split and save the best epoch.")
    parser.add_argument("--early-stop-eval-source", choices=["test", "validation", "train_year"], default="test")
    parser.add_argument(
        "--early-stop-eval-time",
        type=int,
        default=None,
        help="Relative DAT_TGN time id for validation labels. Use 43 for 2013.",
    )
    parser.add_argument("--early-stop-horizon", type=int, default=1)
    parser.add_argument("--data-dir", default=os.environ.get("DAT_TGN_DATA_DIR", "/path/to/processed_dataset"))
    parser.add_argument("--test-user-limit", type=int, default=int(os.environ.get("DAT_TGN_TEST_USER_LIMIT", "50000") or 50000))
    parser.add_argument("--early-stop-patience", type=int, default=int(os.environ.get("DAT_TGN_EARLY_STOP_PATIENCE", "6") or 6))
    parser.add_argument("--min-epochs", type=int, default=int(os.environ.get("DAT_TGN_MIN_EPOCHS", "3") or 3))
    parser.add_argument("--early-stop-metric", choices=["mrr", "acc1", "acc5", "acc10"], default="mrr")
    parser.add_argument("--eval-embedding-batch-size", type=int, default=1024)
    parser.add_argument("--eval-user-batch-size", type=int, default=32)
    parser.add_argument("--eval-candidate-batch-size", type=int, default=2048)
    parser.add_argument("--eval-pe-node-chunk-size", type=int, default=8192)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--amp-dtype", choices=["float16", "bf16", "bfloat16"], default="float16")
    args = parser.parse_args()

    args.device = f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu >= 0 else "cpu"
    set_random_seed(args.seed)

    node_raw_features, edge_raw_features, train_data = load_lstep_processed(args.dataset_name)
    train_neighbor_sampler = get_neighbor_sampler(
        data=train_data,
        sample_neighbor_strategy=args.sample_neighbor_strategy,
        time_scaling_factor=args.time_scaling_factor,
        seed=0,
    )
    train_neg_edge_sampler = NegativeEdgeSampler(
        src_node_ids=train_data.src_node_ids,
        dst_node_ids=train_data.dst_node_ids,
    )
    train_loader = get_idx_data_loader(list(range(len(train_data.src_node_ids))), args.batch_size, shuffle=False)

    use_weighted_sum = args.ablation == "weighted_sum"
    dynamic_backbone = LSTEP(
        node_raw_features=node_raw_features,
        edge_raw_features=edge_raw_features,
        neighbor_sampler=train_neighbor_sampler,
        full_neighbor_sampler=train_neighbor_sampler,
        pe_dim=args.position_feat_dim,
        num_neighbors=args.num_neighbors,
        time_feat_dim=args.time_feat_dim,
        num_fft_batches=args.num_fft_batches,
        dropout=args.dropout,
        weighted_sum=use_weighted_sum,
        concat_pe=False,
        device=args.device,
    )
    link_predictor = MergeLayer(
        input_dim1=node_raw_features.shape[1],
        input_dim2=node_raw_features.shape[1],
        hidden_dim=node_raw_features.shape[1],
        output_dim=1,
    )
    model = nn.Sequential(dynamic_backbone, link_predictor).to(args.device)
    optimizer = create_optimizer(model, args.optimizer, args.learning_rate, args.weight_decay)
    loss_func = nn.BCELoss()
    pe_loss_func = nn.MSELoss()

    save_dir, model_tag, run_name = model_folder(args)
    save_dir.mkdir(parents=True, exist_ok=True)
    model_path = save_dir / f"{run_name}.pkl"
    pe_path = save_dir / f"{model_tag}_pe_seed{args.seed}.pkl"
    last_model_path = save_dir / f"{run_name}_last.pkl"
    last_pe_path = save_dir / f"{model_tag}_pe_seed{args.seed}_last.pkl"
    config_path = save_dir / "official_train_config.json"
    earlystop_metrics_path = save_dir / "official_earlystop_m1_metrics.jsonl"

    early_eval = None
    if args.early_stop_on_dat_tgn_m1:
        from evaluate_lstep_dat_tgn_fullrank import evaluate_horizon, load_dat_tgn_eval, load_mapping

        mapping = load_mapping(args.dataset_name)
        dat_tgn_eval = load_dat_tgn_eval(
            args.data_dir,
            mapping,
            args.test_user_limit,
            args.early_stop_eval_source,
            args.early_stop_eval_time,
        )
        eval_args = SimpleNamespace(**vars(args))
        eval_args.embedding_batch_size = args.eval_embedding_batch_size
        eval_args.user_batch_size = args.eval_user_batch_size
        eval_args.candidate_batch_size = args.eval_candidate_batch_size
        eval_args.pe_node_chunk_size = args.eval_pe_node_chunk_size
        eval_args.out_dir = "dat_tgn_lstep_results"
        early_eval = {
            "evaluate_horizon": evaluate_horizon,
            "mapping": mapping,
            "dat_tgn": dat_tgn_eval,
            "args": eval_args,
            "best_score": -float("inf"),
            "best_epoch": 0,
            "epochs_without_improvement": 0,
        }

    print(json.dumps({
        "dataset_name": args.dataset_name,
        "device": args.device,
        "num_edges": int(train_data.num_interactions),
        "num_nodes_with_padding": int(node_raw_features.shape[0]),
        "node_feat_dim": int(node_raw_features.shape[1]),
        "edge_feat_dim": int(edge_raw_features.shape[1]),
        "num_epochs": args.num_epochs,
        "batch_size": args.batch_size,
        "num_neighbors": args.num_neighbors,
        "num_fft_batches": args.num_fft_batches,
        "time_gap": args.time_gap,
        "early_stop_on_dat_tgn_m1": args.early_stop_on_dat_tgn_m1,
        "early_stop_eval_source": args.early_stop_eval_source,
        "early_stop_eval_time": args.early_stop_eval_time,
        "early_stop_horizon": args.early_stop_horizon,
        "early_stop_patience": args.early_stop_patience,
        "early_stop_metric": args.early_stop_metric,
        "parameters": int(get_parameter_sizes(model)),
        "save_dir": str(save_dir),
    }, indent=2))

    first_indices = next(iter(train_loader)).numpy()
    first_src = train_data.src_node_ids[first_indices]
    first_dst = train_data.dst_node_ids[first_indices]
    edge_index = torch.from_numpy(np.array([first_src.tolist() + first_dst.tolist(),
                                            first_dst.tolist() + first_src.tolist()]))
    num_nodes = node_raw_features.shape[0]
    if args.pe_type == "random_walk":
        initial_pe = RandomWalkPE(edge_index, num_nodes, args.position_feat_dim)
    else:
        k = min(num_nodes - 1, args.position_feat_dim)
        initial_pe, _ = LaplacianPE(edge_index, num_nodes, k)
        if initial_pe.shape[1] < args.position_feat_dim:
            pad = torch.zeros((initial_pe.shape[0], args.position_feat_dim - initial_pe.shape[1]))
            initial_pe = torch.cat([initial_pe, pad], dim=1)
    initial_pe = initial_pe.to(args.device, dtype=torch.float32)

    start_time = time.time()
    final_trained_pe = None
    for epoch in range(args.num_epochs):
        model.train()
        model[0].set_neighbor_sampler(train_neighbor_sampler)
        positional_encoding = torch.tensor([], device=args.device)
        train_losses = []
        train_metrics = []
        loader_tqdm = tqdm(train_loader, ncols=120, desc=f"epoch {epoch + 1}/{args.num_epochs}")
        last_batch_idx = len(loader_tqdm) - 1

        for batch_idx, batch_indices in enumerate(loader_tqdm):
            batch_indices = batch_indices.numpy()
            batch_src = train_data.src_node_ids[batch_indices]
            batch_dst = train_data.dst_node_ids[batch_indices]
            batch_ts = train_data.node_interact_times[batch_indices]
            batch_eid = train_data.edge_ids[batch_indices]
            _, batch_neg_dst = train_neg_edge_sampler.sample(size=len(batch_src))
            batch_neg_src = batch_src

            positional_encoding = positional_encoding.to(args.device)
            if batch_idx == 0:
                current_pe = initial_pe
                pe_loss = torch.tensor(0.0, device=args.device)
                loss = None
            else:
                if positional_encoding.shape[1] > args.num_fft_batches:
                    positional_encoding = torch.clone(positional_encoding[:, -args.num_fft_batches:, :])

                batch_nodes = torch.from_numpy(np.array(batch_src.tolist() + batch_dst.tolist())).unique().numpy()
                fft_pe = model[0].fourier_transform_pe(batch_nodes, positional_encoding, batch_idx)
                current_pe = torch.clone(positional_encoding[:, -1, :])
                current_pe[torch.from_numpy(batch_nodes)] = fft_pe

                pos_src = model[0].combining_pe_raw_feat(current_pe, batch_src, batch_ts, args.num_neighbors, args.time_gap)
                pos_dst = model[0].combining_pe_raw_feat(current_pe, batch_dst, batch_ts, args.num_neighbors, args.time_gap)
                neg_src = pos_src
                neg_dst = model[0].combining_pe_raw_feat(current_pe, batch_neg_dst, batch_ts, args.num_neighbors, args.time_gap)

                pos_prob = model[1](pos_src, pos_dst).squeeze(dim=-1).sigmoid().clamp(0, 1)
                neg_prob = model[1](neg_src, neg_dst).squeeze(dim=-1).sigmoid().clamp(0, 1)
                predicts = torch.cat([pos_prob, neg_prob], dim=0)
                labels = torch.cat([torch.ones_like(pos_prob), torch.zeros_like(neg_prob)], dim=0)
                lp_loss = loss_func(predicts, labels)

                pos_src_pe = current_pe[torch.from_numpy(batch_src)]
                pos_dst_pe = current_pe[torch.from_numpy(batch_dst)]
                neg_src_pe = current_pe[torch.from_numpy(batch_neg_src)]
                neg_dst_pe = current_pe[torch.from_numpy(batch_neg_dst)]
                pe_loss = pe_loss_func(pos_src_pe, pos_dst_pe) - args.neg_sample_weight * pe_loss_func(neg_src_pe, neg_dst_pe)
                loss = (1.0 - args.pe_weight) * lp_loss + args.pe_weight * pe_loss
                train_losses.append(float(lp_loss.detach().cpu()))
                if args.log_metrics:
                    train_metrics.append(get_link_prediction_metrics(predicts.detach(), labels.detach()))

            batch_nodes = torch.from_numpy(np.array(batch_src.tolist() + batch_dst.tolist())).unique().numpy()
            new_pe = model[0].update_pe(
                pe=current_pe,
                node_ids=batch_nodes,
                edge_ids=batch_eid,
                batch_src_node_ids=batch_src,
                batch_dst_node_ids=batch_dst,
                node_interact_times=batch_ts,
                current_time=batch_ts.max(),
                num_neighbors=args.num_neighbors,
                time_gap=args.time_gap,
            )
            if batch_idx > 0:
                current_pe = new_pe
            positional_encoding = torch.cat([positional_encoding, current_pe.unsqueeze(1)], dim=1)

            if batch_idx > 0 and loss is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            if batch_idx == last_batch_idx:
                final_trained_pe = positional_encoding.detach().cpu()
            positional_encoding = positional_encoding.detach().cpu()
            loader_tqdm.set_description(f"epoch {epoch + 1}/{args.num_epochs} batch {batch_idx + 1} pe_loss {float(pe_loss.detach().cpu()):.6f}")

        row = {
            "epoch": epoch + 1,
            "train_lp_loss": float(np.mean(train_losses)) if train_losses else 0.0,
            "elapsed_seconds": round(time.time() - start_time, 2),
        }
        if train_metrics:
            for key in train_metrics[0]:
                row[f"train_{key}"] = float(np.mean([m[key] for m in train_metrics]))
        print(json.dumps(row, indent=2))

        if args.early_stop_on_dat_tgn_m1:
            torch.save(model.state_dict(), last_model_path)
            torch.save(final_trained_pe, last_pe_path)
            model.eval()
            eval_row = early_eval["evaluate_horizon"](
                model,
                final_trained_pe.to(args.device, dtype=torch.float32),
                early_eval["mapping"],
                early_eval["dat_tgn"],
                args.early_stop_horizon,
                early_eval["args"],
            )
            eval_row["epoch"] = epoch + 1
            eval_row["monitor_metric"] = args.early_stop_metric
            eval_row["monitor_score"] = eval_row[args.early_stop_metric]
            with earlystop_metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(eval_row) + "\n")
            print(json.dumps({"dat_tgn_m1_eval": eval_row}, indent=2))

            score = float(eval_row[args.early_stop_metric])
            if score > early_eval["best_score"]:
                early_eval["best_score"] = score
                early_eval["best_epoch"] = epoch + 1
                early_eval["epochs_without_improvement"] = 0
                torch.save(model.state_dict(), model_path)
                torch.save(final_trained_pe, pe_path)
                print(f"saved best DAT_TGN M=1 checkpoint at epoch {epoch + 1}: {args.early_stop_metric}={score:.6f}")
            else:
                early_eval["epochs_without_improvement"] += 1

            if (
                epoch + 1 >= args.min_epochs
                and args.early_stop_patience > 0
                and early_eval["epochs_without_improvement"] >= args.early_stop_patience
            ):
                print(
                    f"early stopping at epoch {epoch + 1}; best_epoch={early_eval['best_epoch']} "
                    f"best_{args.early_stop_metric}={early_eval['best_score']:.6f}"
                )
                break
        else:
            torch.save(model.state_dict(), model_path)
            torch.save(final_trained_pe, pe_path)
        with config_path.open("w", encoding="utf-8") as f:
            json.dump(vars(args) | {
                "model_tag": model_tag,
                "run_name": run_name,
                "model_path": str(model_path),
                "pe_path": str(pe_path),
                "last_model_path": str(last_model_path),
                "last_pe_path": str(last_pe_path),
                "parameters": int(get_parameter_sizes(model)),
                "saved_epoch": epoch + 1,
                "best_epoch": early_eval["best_epoch"] if early_eval else epoch + 1,
                "best_score": early_eval["best_score"] if early_eval else None,
            }, f, indent=2)

    if args.early_stop_on_dat_tgn_m1:
        print(f"saved best-epoch model: {model_path}")
        print(f"saved best-epoch positional encoding: {pe_path}")
        print(f"early-stop trace: {earlystop_metrics_path}")
    else:
        print(f"saved final-epoch model: {model_path}")
        print(f"saved final-epoch positional encoding: {pe_path}")


if __name__ == "__main__":
    main()
