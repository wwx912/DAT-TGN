#!/usr/bin/env python3
"""Run EAGLE-Structure with the DAT_TGN ORCID full-rank protocol.

The official EAGLE link-prediction scripts evaluate against sampled negatives.
This adapter keeps the EAGLE temporal-PPR scoring rule, but evaluates DAT_TGN
M=1 labels against the full target vocabulary:

* company prediction: rank all 20,000 companies;
* role prediction: rank all 25 roles.

It also supports the DAT_TGN validation split used for tuning:

* train_until=42, eval_time=43 -> validate on 2013;
* train_until=43, horizon=1 -> test on 2014.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
import pickle
import sys
import time
from collections import defaultdict
from itertools import product
from pathlib import Path
from typing import Any, DefaultDict

import numpy as np


FORMAL_DATASET = (
    "dataset/"
    "long_term_orcid_academic_all_val2013_canon_top20000_min5_role_v2_textconf_min5"
)


def numpy_pickle_compat() -> None:
    # Some pickles were created with NumPy 2.x module names.
    sys.modules.setdefault("numpy._core", np.core)
    sys.modules.setdefault("numpy._core.multiarray", np.core.multiarray)


def local_company_id(company_id: int, user_offset: int) -> int:
    company_id = int(company_id)
    return company_id - user_offset if company_id >= user_offset else company_id


def parse_int_list(raw: str) -> list[int]:
    return [int(x.strip()) for x in str(raw).split(",") if x.strip()]


def parse_float_list(raw: str) -> list[float]:
    return [float(x.strip()) for x in str(raw).split(",") if x.strip()]


def resolve_project_root(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()
    env_root = os.environ.get("DAT_TGN_PROJECT_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()

    cwd = Path.cwd().resolve()
    for path in [cwd, *cwd.parents]:
        if (path / "DAT_TGN.py").exists() and (path / "dataset").exists():
            return path
    for path in [cwd, *cwd.parents]:
        candidate = path / "DAT-TGN"
        if (candidate / "DAT_TGN.py").exists() and (candidate / "dataset").exists():
            return candidate
    return cwd


def resolve_data_dir(project_root: Path, explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()
    env_data = os.environ.get("DAT_TGN_DATA_DIR")
    if env_data:
        return Path(env_data).expanduser().resolve()
    return (project_root / FORMAL_DATASET).resolve()


def resolve_eagle_link_dir(project_root: Path, explicit: str | None) -> Path:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    env_dir = os.environ.get("EAGLE_LINK_DIR")
    if env_dir:
        candidates.append(Path(env_dir).expanduser())

    cwd = Path.cwd().resolve()
    candidates.extend(
        [
            cwd,
            cwd / "link_prediction",
            project_root / "external" / "EAGLE" / "link_prediction",
            project_root.parent / "external" / "EAGLE" / "link_prediction",
        ]
    )
    for candidate in candidates:
        candidate = candidate.resolve()
        if (candidate / "utils" / "util.py").exists():
            return candidate
    checked = "\n".join(str(x) for x in candidates)
    raise FileNotFoundError(f"Could not find EAGLE link_prediction dir. Checked:\n{checked}")


def import_eagle_util(eagle_link_dir: Path):
    sys.path.insert(0, str(eagle_link_dir))
    util = importlib.import_module("utils.util")
    return util.tppr_node_finder, util.set_random_seed


def load_dat_tgn(data_dir: Path):
    numpy_pickle_compat()
    with (data_dir / "train_data.pickle").open("rb") as f:
        train = pickle.load(f)["data"]
    with (data_dir / "test_data.pickle").open("rb") as f:
        test = pickle.load(f)["data"]
    with (data_dir / "preprocess_meta.json").open("r", encoding="utf-8") as f:
        meta = json.load(f)
    return train, test, meta


def collect_histories(train: tuple[Any, ...], train_until: int) -> dict[int, list[tuple[int, int, int]]]:
    user_cnt, comp_cnt, job_cnt, _, train_job, train_comp, _, train_start, _ = train
    histories: dict[int, list[tuple[int, int, int]]] = {}
    for uid, comps in train_comp.items():
        uid = int(uid)
        jobs = train_job.get(uid, [])
        starts = train_start.get(uid, [])
        seq: list[tuple[int, int, int]] = []
        for comp, job, start in zip(comps, jobs, starts):
            ts = int(start)
            if ts > int(train_until):
                continue
            c = local_company_id(int(comp), int(user_cnt))
            j = int(job)
            if 0 <= c < int(comp_cnt) and 0 <= j < int(job_cnt):
                seq.append((c, j, ts))
        if seq:
            histories[uid] = sorted(seq, key=lambda x: (x[2], x[0], x[1]))
    return histories


def build_graph(
    train: tuple[Any, ...],
    meta: dict[str, Any],
    task: str,
    train_until: int,
    include_context_edges: bool,
    max_train_users: int,
) -> dict[str, Any]:
    user_cnt, comp_cnt, job_cnt, time_cnt, *_ = train
    histories = collect_histories(train, train_until)
    train_users = sorted(histories)
    if max_train_users > 0:
        train_users = train_users[:max_train_users]

    raw_to_node = {uid: idx + 1 for idx, uid in enumerate(train_users)}
    target_count = int(comp_cnt if task == "company" else job_cnt)
    aux_count = int(job_cnt if task == "company" else comp_cnt)
    target_offset = len(train_users)
    aux_offset = target_offset + target_count
    num_nodes = target_offset + target_count + (aux_count if include_context_edges else 0)

    def target_node(local_id: int) -> int:
        return target_offset + int(local_id) + 1

    def aux_node(local_id: int) -> int:
        return aux_offset + int(local_id) + 1

    rows: list[tuple[int, int, int, int]] = []
    target_popularity = np.zeros(target_count, dtype=np.float64)
    primary_edges = 0
    context_edges = 0

    for uid in train_users:
        src = raw_to_node[uid]
        for comp, job, ts in histories[uid]:
            if task == "company":
                target_local = comp
                context_local = job
            else:
                target_local = job
                context_local = comp

            if include_context_edges:
                rows.append((int(ts), 0, src, aux_node(context_local)))
                context_edges += 1

            rows.append((int(ts), 1, src, target_node(target_local)))
            target_popularity[int(target_local)] += 1.0
            primary_edges += 1

    if not rows:
        raise RuntimeError("No EAGLE training edges were produced.")

    rows.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
    sources = np.asarray([x[2] for x in rows], dtype=np.int32)
    destinations = np.asarray([x[3] for x in rows], dtype=np.int32)

    pop = np.log1p(target_popularity)
    if float(pop.max()) > 0.0:
        pop = pop / float(pop.max())
    # Deterministic micro tie-break for identical popularity values.
    pop = pop + (np.arange(target_count, dtype=np.float64) / max(target_count, 1)) * 1e-6

    return {
        "task": task,
        "histories": histories,
        "train_users": train_users,
        "raw_to_node": raw_to_node,
        "sources": sources,
        "destinations": destinations,
        "target_count": target_count,
        "target_offset": target_offset,
        "aux_count": aux_count if include_context_edges else 0,
        "num_nodes": int(num_nodes),
        "primary_edges": int(primary_edges),
        "context_edges": int(context_edges),
        "target_popularity_prior": pop.astype(np.float64),
        "user_id_offset": int(user_cnt),
        "comp_cnt": int(comp_cnt),
        "job_cnt": int(job_cnt),
        "time_cnt": int(time_cnt),
        "train_until": int(train_until),
        "year_base": int(meta.get("year_base", 1970)),
    }


def build_past_targets(graph: dict[str, Any]) -> dict[int, set[int]]:
    task = graph["task"]
    out: dict[int, set[int]] = {}
    for uid in graph["train_users"]:
        if task == "company":
            out[uid] = {int(comp) for comp, _, _ in graph["histories"][uid]}
        else:
            out[uid] = {int(job) for _, job, _ in graph["histories"][uid]}
    return out


def load_eval_records(
    train: tuple[Any, ...],
    test: tuple[Any, ...],
    graph: dict[str, Any],
    eval_source: str,
    eval_time: int,
    user_limit: int,
    company_label_mode: str,
    role_label_mode: str,
) -> list[tuple[int, int, list[int], set[int]]]:
    task = graph["task"]
    user_cnt, comp_cnt, job_cnt, _, train_job, train_comp, _, train_start, _ = train
    raw_to_node = graph["raw_to_node"]
    past_targets = build_past_targets(graph)

    eval_source = str(eval_source).lower()
    future_companies: dict[int, dict[int, set[int]]] = {}
    future_jobs: dict[int, dict[int, set[int]]] = {}

    if eval_source in {"test", "test_data", "future"}:
        future_companies, future_jobs, test_user_seed = test
        eval_users = [
            int(uid)
            for uid, _ in test_user_seed
            if int(uid) in raw_to_node and int(uid) in graph["histories"]
        ]
    elif eval_source in {"validation", "val", "train_year"}:
        users_with_labels: set[int] = set()
        for uid, comps in train_comp.items():
            uid = int(uid)
            if uid not in raw_to_node or uid not in graph["histories"]:
                continue
            jobs = train_job.get(uid, [])
            starts = train_start.get(uid, [])
            comp_labels: set[int] = set()
            job_labels: set[int] = set()
            for comp, job, ts in zip(comps, jobs, starts):
                if int(ts) != int(eval_time):
                    continue
                c = local_company_id(int(comp), int(user_cnt))
                j = int(job)
                if 0 <= c < int(comp_cnt) and 0 <= j < int(job_cnt):
                    comp_labels.add(int(comp))
                    job_labels.add(j)
            if comp_labels or job_labels:
                users_with_labels.add(uid)
                if comp_labels:
                    future_companies[uid] = {int(eval_time): comp_labels}
                if job_labels:
                    future_jobs[uid] = {int(eval_time): job_labels}
        eval_users = sorted(users_with_labels)
    else:
        raise ValueError(f"Unknown eval_source: {eval_source}")

    if user_limit > 0:
        eval_users = eval_users[:user_limit]

    records: list[tuple[int, int, list[int], set[int]]] = []
    for uid in eval_users:
        if task == "company":
            raw_labels = future_companies.get(uid, {}).get(int(eval_time), set())
            labels = sorted(
                {
                    local_company_id(int(x), int(user_cnt))
                    for x in raw_labels
                    if 0 <= local_company_id(int(x), int(user_cnt)) < int(graph["target_count"])
                }
            )
            if company_label_mode == "new_only":
                labels = [x for x in labels if x not in past_targets.get(uid, set())]
        else:
            raw_labels = future_jobs.get(uid, {}).get(int(eval_time), set())
            labels = sorted({int(x) for x in raw_labels if 0 <= int(x) < int(graph["target_count"])})
            if role_label_mode == "new_only":
                labels = [x for x in labels if x not in past_targets.get(uid, set())]

        if labels:
            records.append((uid, int(raw_to_node[uid]), labels, past_targets.get(uid, set())))

    return records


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


def train_tppr_state(
    tppr_node_finder,
    graph: dict[str, Any],
    topk: int,
    alpha: float,
    beta: float,
    sim: str,
) -> tuple[Any, float]:
    finder = tppr_node_finder(int(graph["num_nodes"]) + 1, int(topk), float(alpha), float(beta), str(sim))
    finder.reset_tppr()
    source_nodes = np.concatenate([graph["sources"], graph["destinations"]]).astype(np.int32, copy=False)
    start = time.time()
    _ = finder.precompute_link_prediction(source_nodes, 0)
    elapsed = time.time() - start
    return finder, elapsed


def build_target_inverted_index(finder: Any, target_offset: int, target_count: int):
    ppr_list = finder.PPR_list[0]
    inverted: DefaultDict[int, list[tuple[int, float]]] = defaultdict(list)
    nonempty_targets = 0
    for local_id in range(int(target_count)):
        node_id = int(target_offset) + local_id + 1
        ppr = ppr_list[node_id]
        if len(ppr) > 0:
            nonempty_targets += 1
        for key, weight in ppr.items():
            w = float(weight)
            if w != 0.0:
                inverted[int(key)].append((local_id, w))
    return ppr_list, inverted, nonempty_targets


def sparse_user_scores(
    ppr_list: Any,
    user_node_id: int,
    target_inverted: dict[int, list[tuple[int, float]]],
) -> dict[int, float]:
    out: dict[int, float] = {}
    source_ppr = ppr_list[int(user_node_id)]
    for key, source_weight in source_ppr.items():
        entries = target_inverted.get(int(key))
        if not entries:
            continue
        sw = float(source_weight)
        for local_id, target_weight in entries:
            out[local_id] = out.get(local_id, 0.0) + sw * target_weight
    return out


def filtered_rank(scores: np.ndarray, label: int, filtered: set[int]) -> int:
    pos = scores[int(label)]
    higher = int(np.sum(scores > pos))
    if filtered:
        ids = np.fromiter(
            (int(x) for x in filtered if 0 <= int(x) < scores.shape[0]),
            dtype=np.int64,
        )
        if ids.size:
            higher -= int(np.sum(scores[ids] > pos))
    return higher + 1


def evaluate_fullrank(
    finder: Any,
    graph: dict[str, Any],
    records: list[tuple[int, int, list[int], set[int]]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    if not records:
        return {
            "mrr": 0.0,
            "mrr_pct": 0.0,
            "acc1": 0.0,
            "acc5": 0.0,
            "acc10": 0.0,
            "labels": 0,
            "eval_users_with_labels": 0,
            "nonempty_targets": 0,
        }

    ppr_list, target_inverted, nonempty_targets = build_target_inverted_index(
        finder,
        int(graph["target_offset"]),
        int(graph["target_count"]),
    )
    base_scores = np.zeros(int(graph["target_count"]), dtype=np.float64)
    if args.popularity_tie_breaker:
        base_scores += float(args.tie_breaker_weight) * graph["target_popularity_prior"]

    ranks: list[int] = []
    start = time.time()
    for idx, (_, user_node_id, labels, past_targets) in enumerate(records, start=1):
        scores = base_scores.copy()
        sparse_scores = sparse_user_scores(ppr_list, user_node_id, target_inverted)
        if sparse_scores:
            ids = np.fromiter(sparse_scores.keys(), dtype=np.int64)
            vals = np.fromiter(sparse_scores.values(), dtype=np.float64)
            scores[ids] += vals

        label_set = set(labels)
        for label in labels:
            filtered = label_set - {int(label)}
            if graph["task"] == "company" and args.filter_company_history_candidates:
                filtered = filtered | set(past_targets)
            ranks.append(filtered_rank(scores, int(label), filtered))

        if args.progress_every > 0 and idx % args.progress_every == 0:
            done = idx / len(records)
            print(
                f"[{graph['task']}] ranked {idx}/{len(records)} users "
                f"({done:.1%}), labels={len(ranks)}",
                flush=True,
            )

    metrics = metric_summary(ranks)
    return {
        "mrr": round(metrics["mrr"], 8),
        "mrr_pct": round(metrics["mrr"] * 100.0, 6),
        "acc1": round(metrics["acc1"], 6),
        "acc5": round(metrics["acc5"], 6),
        "acc10": round(metrics["acc10"], 6),
        "labels": int(len(ranks)),
        "eval_users_with_labels": int(len(records)),
        "nonempty_targets": int(nonempty_targets),
        "eval_seconds": round(time.time() - start, 3),
    }


def read_best_params(path: Path, tasks: list[str], metric: str) -> dict[str, dict[str, Any]]:
    best: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            task = row.get("task")
            if task not in tasks:
                continue
            score = float(row.get(metric, 0.0))
            if task not in best or score > float(best[task].get(metric, 0.0)):
                best[task] = row
    missing = [task for task in tasks if task not in best]
    if missing:
        raise RuntimeError(f"No best params for task(s) {missing} in {path}")
    return best


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def make_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--eagle-link-dir", default=None)
    parser.add_argument("--task", choices=["company", "role", "both"], default="both")
    parser.add_argument("--train-until", type=int, default=None)
    parser.add_argument("--eval-source", choices=["validation", "train_year", "test"], default="validation")
    parser.add_argument("--eval-time", type=int, default=None)
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--test-user-limit", type=int, default=int(os.environ.get("DAT_TGN_TEST_USER_LIMIT", "50000") or 50000))
    parser.add_argument("--company-label-mode", choices=["all", "new_only"], default="all")
    parser.add_argument("--role-label-mode", choices=["all", "new_only"], default="all")
    parser.add_argument("--filter-company-history-candidates", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-context-edges", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-train-users", type=int, default=int(os.environ.get("DAT_TGN_EAGLE_MAX_TRAIN_USERS", "0") or 0))
    parser.add_argument("--topk-list", default=os.environ.get("DAT_TGN_EAGLE_TOPK_LIST", "50,100"))
    parser.add_argument("--alpha-list", default=os.environ.get("DAT_TGN_EAGLE_ALPHA_LIST", "0.5,0.9"))
    parser.add_argument("--beta-list", default=os.environ.get("DAT_TGN_EAGLE_BETA_LIST", "0.5,0.8"))
    parser.add_argument("--sim", default="mul_wo_norm")
    parser.add_argument("--best-from-jsonl", default=None)
    parser.add_argument("--select-metric", choices=["mrr", "acc1", "acc5", "acc10"], default="mrr")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--result-name", default=None)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--popularity-tie-breaker", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--tie-breaker-weight", type=float, default=1e-12)
    parser.add_argument("--progress-every", type=int, default=1000)
    return parser


def main() -> None:
    args = make_arg_parser().parse_args()
    project_root = resolve_project_root(args.project_root)
    data_dir = resolve_data_dir(project_root, args.data_dir)
    eagle_link_dir = resolve_eagle_link_dir(project_root, args.eagle_link_dir)
    tppr_node_finder, set_random_seed = import_eagle_util(eagle_link_dir)
    set_random_seed(args.seed)

    train, test, meta = load_dat_tgn(data_dir)
    if args.train_until is None:
        args.train_until = int(meta.get("train_until", int(meta["train_split_year"]) - int(meta["year_base"])))
    if args.eval_time is None:
        args.eval_time = int(args.train_until) + int(args.horizon)

    tasks = ["company", "role"] if args.task == "both" else [args.task]
    out_dir = Path(args.out_dir) if args.out_dir else project_root / "eagle_dat_tgn_official" / "results"
    out_dir = out_dir.expanduser().resolve()
    result_name = args.result_name or f"eagle_structure_{args.eval_source}_trainuntil{args.train_until}"
    jsonl_path = out_dir / f"{result_name}.jsonl"
    csv_path = out_dir / f"{result_name}.csv"

    best_params = None
    if args.best_from_jsonl:
        best_params = read_best_params(Path(args.best_from_jsonl).expanduser().resolve(), tasks, args.select_metric)

    all_rows: list[dict[str, Any]] = []
    print(
        json.dumps(
            {
                "method": "EAGLE-Structure",
                "project_root": str(project_root),
                "data_dir": str(data_dir),
                "eagle_link_dir": str(eagle_link_dir),
                "tasks": tasks,
                "train_until": args.train_until,
                "eval_source": args.eval_source,
                "eval_time": args.eval_time,
                "test_user_limit": args.test_user_limit,
                "include_context_edges": args.include_context_edges,
                "max_train_users": args.max_train_users,
                "out_jsonl": str(jsonl_path),
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )

    for task in tasks:
        graph = build_graph(
            train=train,
            meta=meta,
            task=task,
            train_until=int(args.train_until),
            include_context_edges=bool(args.include_context_edges),
            max_train_users=int(args.max_train_users),
        )
        records = load_eval_records(
            train=train,
            test=test,
            graph=graph,
            eval_source=args.eval_source,
            eval_time=int(args.eval_time),
            user_limit=int(args.test_user_limit),
            company_label_mode=args.company_label_mode,
            role_label_mode=args.role_label_mode,
        )

        if best_params:
            chosen = best_params[task]
            combos = [(int(chosen["topk"]), float(chosen["alpha"]), float(chosen["beta"]))]
            print(f"[{task}] using best validation params: {combos[0]}", flush=True)
        else:
            combos = list(product(parse_int_list(args.topk_list), parse_float_list(args.alpha_list), parse_float_list(args.beta_list)))

        print(
            json.dumps(
                {
                    "task": task,
                    "target_count": graph["target_count"],
                    "train_users": len(graph["train_users"]),
                    "primary_edges": graph["primary_edges"],
                    "context_edges": graph["context_edges"],
                    "num_nodes": graph["num_nodes"],
                    "eval_users_with_labels": len(records),
                    "param_combos": combos,
                },
                ensure_ascii=False,
                indent=2,
            ),
            flush=True,
        )

        for topk, alpha, beta in combos:
            print(f"[{task}] building TPPR: topk={topk}, alpha={alpha}, beta={beta}", flush=True)
            finder, train_seconds = train_tppr_state(
                tppr_node_finder=tppr_node_finder,
                graph=graph,
                topk=int(topk),
                alpha=float(alpha),
                beta=float(beta),
                sim=args.sim,
            )
            metrics = evaluate_fullrank(finder=finder, graph=graph, records=records, args=args)
            row = {
                "method": "EAGLE-Structure",
                "task": task,
                "train_until": int(args.train_until),
                "eval_source": args.eval_source,
                "eval_time": int(args.eval_time),
                "eval_year": int(graph["year_base"]) + int(args.eval_time),
                "topk": int(topk),
                "alpha": float(alpha),
                "beta": float(beta),
                "sim": args.sim,
                "include_context_edges": bool(args.include_context_edges),
                "max_train_users": int(args.max_train_users),
                "formal_train_users": bool(int(args.max_train_users) <= 0),
                "target_count": int(graph["target_count"]),
                "train_users": int(len(graph["train_users"])),
                "primary_edges": int(graph["primary_edges"]),
                "context_edges": int(graph["context_edges"]),
                "num_nodes": int(graph["num_nodes"]),
                "train_seconds": round(float(train_seconds), 3),
                **metrics,
            }
            append_jsonl(jsonl_path, row)
            all_rows.append(row)
            print(json.dumps(row, ensure_ascii=False, indent=2), flush=True)

    write_csv(csv_path, all_rows)
    print(f"Saved JSONL: {jsonl_path}", flush=True)
    print(f"Saved CSV: {csv_path}", flush=True)


if __name__ == "__main__":
    main()
