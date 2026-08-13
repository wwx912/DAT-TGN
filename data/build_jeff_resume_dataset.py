#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build DAT_TGN-format datasets from the Kaggle structured resumes sample.

The source data is small and much sparser than ORCID, so this builder keeps the
full normalized employer/title vocabulary by default. It creates two temporal
splits:

* validation split: histories <= 2016, labels at 2017;
* final test split: histories <= 2017, labels at 2018.

The output format matches the pickles consumed by baselines.py and
convert_dat_tgn_to_recbole.py.
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


DEFAULT_SOURCE_DIR = Path("data_sources/jeff_resume")
DEFAULT_OUT_ROOT = Path("dataset")


COMPANY_SUFFIXES = {
    "inc", "incorporated", "llc", "ltd", "limited", "corp", "corporation",
    "co", "company", "plc", "lp", "llp", "gmbh", "sa", "ag",
}


def normalize_text(value: Any) -> str:
    if pd.isna(value):
        return ""
    text = str(value).casefold().strip()
    text = text.replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_company(value: Any) -> str:
    text = normalize_text(value)
    if not text:
        return ""
    parts = text.split()
    while parts and parts[-1] in COMPANY_SUFFIXES:
        parts.pop()
    return " ".join(parts).strip() or text


def parse_year(value: Any) -> int | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    if not text or text.casefold() in {"present", "current", "now"}:
        return None
    match = re.search(r"(19\d{2}|20\d{2})", text)
    if match:
        return int(match.group(1))
    nums = re.findall(r"\d+", text)
    if not nums:
        return None
    year = int(nums[-1])
    if year < 100:
        return 2000 + year if year <= 30 else 1900 + year
    return year


def parse_duration(start_year: int, end_value: Any, max_year: int) -> int:
    end_year = parse_year(end_value)
    if end_year is None:
        end_year = max_year
    return max(int(end_year) - int(start_year) + 1, 1)


def read_experience(source_dir: Path) -> pd.DataFrame:
    path = source_dir / "jeff_experience_expanded.csv"
    df = pd.read_csv(path)
    required = {"person_id", "title", "firm", "start_date", "end_date", "location"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{path} missing required columns: {missing}")

    df["start_year"] = df["start_date"].map(parse_year)
    df["company_norm"] = df["firm"].map(normalize_company)
    df["title_norm"] = df["title"].map(normalize_text)
    df = df.dropna(subset=["start_year"]).copy()
    df["start_year"] = df["start_year"].astype(int)
    df = df[(df["company_norm"] != "") & (df["title_norm"] != "")]
    df = df.sort_values(["person_id", "start_year", "start_date", "firm", "title"]).reset_index(drop=True)
    return df


def build_vocab(values: pd.Series, topk: int, min_freq: int) -> tuple[dict[str, int], dict[str, int]]:
    counts = Counter(values)
    items = [(key, cnt) for key, cnt in counts.items() if cnt >= int(min_freq)]
    items.sort(key=lambda kv: (-kv[1], kv[0]))
    if int(topk) > 0:
        items = items[: int(topk)]
    mapping = {key: idx for idx, (key, _) in enumerate(items)}
    return mapping, dict(items)


def nested_future() -> defaultdict[int, defaultdict[int, set[int]]]:
    return defaultdict(lambda: defaultdict(set))


def plain_nested(d: defaultdict[int, defaultdict[int, set[int]]]) -> dict[int, dict[int, set[int]]]:
    return {int(uid): {int(t): set(vals) for t, vals in by_time.items()} for uid, by_time in d.items()}


def build_split(
    df: pd.DataFrame,
    out_dir: Path,
    split_year: int,
    eval_year: int,
    company_vocab: dict[str, int],
    title_vocab: dict[str, int],
    company_counts: dict[str, int],
    title_counts: dict[str, int],
    year_base: int,
    max_year: int,
    source_dir: Path,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    filtered = df[df["company_norm"].isin(company_vocab) & df["title_norm"].isin(title_vocab)].copy()

    person_ids = sorted(filtered["person_id"].astype(int).unique())
    person_to_uid = {pid: idx for idx, pid in enumerate(person_ids)}
    uid_to_person = {idx: pid for pid, idx in person_to_uid.items()}

    user_cnt = len(person_ids)
    comp_cnt = len(company_vocab)
    job_cnt = len(title_vocab)
    time_cnt = max_year - year_base + 1

    train_job: dict[int, list[int]] = {}
    train_comp: dict[int, list[int]] = {}
    train_dur: dict[int, list[int]] = {}
    train_start: dict[int, list[int]] = {}
    app_times: dict[int, list[int]] = {}
    future_companies = nested_future()
    future_jobs = nested_future()

    dropped_future_company = 0
    dropped_future_title = 0
    event_rows = 0

    for pid, group in filtered.groupby("person_id", sort=True):
        uid = person_to_uid[int(pid)]
        seq = []
        for _, row in group.iterrows():
            year = int(row["start_year"])
            time_id = year - year_base
            if time_id < 0 or time_id >= time_cnt:
                continue
            comp_local = company_vocab.get(row["company_norm"])
            title_local = title_vocab.get(row["title_norm"])
            if comp_local is None:
                dropped_future_company += int(year > split_year)
                continue
            if title_local is None:
                dropped_future_title += int(year > split_year)
                continue
            global_comp = user_cnt + int(comp_local)
            duration = parse_duration(year, row.get("end_date"), max_year)
            seq.append((time_id, global_comp, int(title_local), duration))

        seq.sort(key=lambda x: (x[0], x[1], x[2]))
        if not seq:
            continue
        train_start[uid] = [x[0] for x in seq]
        train_comp[uid] = [x[1] for x in seq]
        train_job[uid] = [x[2] for x in seq]
        train_dur[uid] = [x[3] for x in seq]
        app_times[uid] = [x[0] for x in seq]
        event_rows += len(seq)

        for time_id, global_comp, title_local, _ in seq:
            year = year_base + int(time_id)
            if year > int(split_year):
                future_companies[uid][time_id].add(global_comp)
                future_jobs[uid][time_id].add(title_local)

    train_until = int(split_year) - int(year_base)
    eval_time = int(eval_year) - int(year_base)
    test_user_seed: list[tuple[int, int]] = []
    for uid in sorted(train_comp):
        has_history = any(int(t) <= train_until for t in train_start[uid])
        has_label = bool(future_companies[uid].get(eval_time) or future_jobs[uid].get(eval_time))
        if has_history and has_label:
            test_user_seed.append((int(uid), int(eval_time)))

    train_tuple = (
        int(user_cnt),
        int(comp_cnt),
        int(job_cnt),
        int(time_cnt),
        train_job,
        train_comp,
        train_dur,
        train_start,
        app_times,
    )
    test_tuple = (plain_nested(future_companies), plain_nested(future_jobs), test_user_seed)

    with (out_dir / "train_data.pickle").open("wb") as f:
        pickle.dump({"data": train_tuple}, f, protocol=pickle.HIGHEST_PROTOCOL)
    with (out_dir / "test_data.pickle").open("wb") as f:
        pickle.dump({"data": test_tuple}, f, protocol=pickle.HIGHEST_PROTOCOL)

    company_id_to_name = {idx: name for name, idx in company_vocab.items()}
    title_id_to_name = {idx: name for name, idx in title_vocab.items()}
    with (out_dir / "company_vocab.json").open("w", encoding="utf-8") as f:
        json.dump(company_id_to_name, f, ensure_ascii=False, indent=2)
    with (out_dir / "job_vocab.json").open("w", encoding="utf-8") as f:
        json.dump(title_id_to_name, f, ensure_ascii=False, indent=2)
    with (out_dir / "user_mapping.json").open("w", encoding="utf-8") as f:
        json.dump({str(uid): int(pid) for uid, pid in uid_to_person.items()}, f, ensure_ascii=False, indent=2)

    eval_company_labels = sum(len(v.get(eval_time, set())) for v in future_companies.values())
    eval_job_labels = sum(len(v.get(eval_time, set())) for v in future_jobs.values())
    train_events = sum(
        1
        for uid, starts in train_start.items()
        for t in starts
        if int(t) <= train_until
    )
    meta = {
        "source": "Kaggle structured resumes / jeff_experience_expanded.csv",
        "source_dir": str(source_dir),
        "out_dir": str(out_dir),
        "split_year": int(split_year),
        "eval_year": int(eval_year),
        "train_split_year": int(split_year),
        "year_base": int(year_base),
        "max_year": int(max_year),
        "train_until": int(train_until),
        "eval_time": int(eval_time),
        "user_cnt": int(user_cnt),
        "comp_cnt": int(comp_cnt),
        "job_cnt": int(job_cnt),
        "time_cnt": int(time_cnt),
        "event_rows_after_vocab": int(event_rows),
        "train_events": int(train_events),
        "test_users": int(len(test_user_seed)),
        "future_company_labels_at_eval": int(eval_company_labels),
        "future_job_labels_at_eval": int(eval_job_labels),
        "company_vocab_mode": "normalized_full_dataset",
        "job_vocab_mode": "normalized_full_dataset",
        "company_counts_top10": dict(list(company_counts.items())[:10]),
        "job_counts_top10": dict(list(title_counts.items())[:10]),
        "dropped_future_company": int(dropped_future_company),
        "dropped_future_title": int(dropped_future_title),
        "note": (
            "This dataset is much smaller than ORCID. Splits are temporal by start year; "
            "validation uses 2017 labels and final test uses 2018 labels."
        ),
    }
    with (out_dir / "preprocess_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", default=str(DEFAULT_SOURCE_DIR))
    parser.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    parser.add_argument("--company-topk", type=int, default=0, help="0 keeps all normalized companies.")
    parser.add_argument("--job-topk", type=int, default=0, help="0 keeps all normalized titles.")
    parser.add_argument("--company-min-freq", type=int, default=1)
    parser.add_argument("--job-min-freq", type=int, default=1)
    parser.add_argument("--val-split-year", type=int, default=2016)
    parser.add_argument("--val-eval-year", type=int, default=2017)
    parser.add_argument("--test-split-year", type=int, default=2017)
    parser.add_argument("--test-eval-year", type=int, default=2018)
    parser.add_argument("--year-base", type=int, default=None)
    parser.add_argument("--name-prefix", default="jeff_resume")
    args = parser.parse_args()

    source_dir = Path(args.source_dir)
    out_root = Path(args.out_root)
    df = read_experience(source_dir)
    year_base = int(args.year_base) if args.year_base is not None else int(df["start_year"].min())
    max_year = int(df["start_year"].max())

    company_vocab, company_counts = build_vocab(df["company_norm"], args.company_topk, args.company_min_freq)
    title_vocab, title_counts = build_vocab(df["title_norm"], args.job_topk, args.job_min_freq)
    if not company_vocab or not title_vocab:
        raise RuntimeError("Empty company/title vocabulary after filtering.")

    val_name = f"{args.name_prefix}_val{args.val_eval_year}_fullvocab"
    test_name = f"{args.name_prefix}_test{args.test_eval_year}_fullvocab"
    metas = {
        "validation": build_split(
            df,
            out_root / val_name,
            args.val_split_year,
            args.val_eval_year,
            company_vocab,
            title_vocab,
            company_counts,
            title_counts,
            year_base,
            max_year,
            source_dir,
        ),
        "test": build_split(
            df,
            out_root / test_name,
            args.test_split_year,
            args.test_eval_year,
            company_vocab,
            title_vocab,
            company_counts,
            title_counts,
            year_base,
            max_year,
            source_dir,
        ),
    }
    print(json.dumps(metas, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
