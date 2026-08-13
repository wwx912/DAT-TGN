# -*- coding: utf-8 -*-
"""Core DAT-TGN model, data loader, training primitives, and evaluation.

This replaces the original discrete snapshot GNN path with a duration-aware
ternary TGN, ternary perspective aggregation, triple contrastive learning,
and multi-task prediction heads for temporal career trajectory prediction.

Use train.py for the paper training configuration.
"""

import argparse
import csv
import json
import os
import pickle
import random
import re
import sys
import zlib
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


def _numpy_pickle_compat():
    sys.modules.setdefault("numpy._core", np.core)
    sys.modules.setdefault("numpy._core.multiarray", np.core.multiarray)


def _name_ngrams(name):
    text = re.sub(r"[^a-z0-9]+", " ", str(name).lower()).strip()
    if not text:
        return []
    grams = []
    words = text.split()
    grams.extend(f"w:{word}" for word in words)
    padded = f" {text} "
    for n in (3, 4, 5):
        if len(padded) >= n:
            grams.extend(f"c:{padded[i:i + n]}" for i in range(len(padded) - n + 1))
    return grams


def _clean_meta_text(value):
    return re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()


def _infer_org_type(org_name):
    text = f" {_clean_meta_text(org_name)} "
    compact = text.replace(" ", "")
    if any(k in text for k in [" hospital ", " clinic ", " medical center ", " health system ", " healthcare "]):
        return "hospital_clinic"
    if any(k in text for k in [" university ", " universitat ", " universite ", " universidad ", " college "]):
        return "university_college"
    if any(k in text for k in [" medical school ", " graduate school ", " school of "]):
        return "university_college"
    if any(k in text for k in [" institute ", " institut ", " academy ", " laboratory ", " laboratories "]):
        return "research_institute"
    if any(k in text for k in [" center ", " centre ", " research centre ", " research center "]):
        return "research_center"
    if any(k in text for k in [" ministry ", " government ", " agency ", " council ", " department of "]):
        return "government_agency"
    if any(k in text for k in [" foundation ", " association ", " society ", " nonprofit ", " non profit "]):
        return "foundation_society"
    if any(k in text for k in [" corporation ", " company ", " inc ", " ltd ", " llc ", " gmbh ", " pharma ", " biotech "]):
        return "company_industry"
    if any(k in compact for k in ["universidade", "universitario", "universitaria"]):
        return "university_college"
    return "other_org"


def _add_hashed_feature(features, row, token, dim, weight=1.0):
    if not token:
        return
    bucket = zlib.crc32(token.encode("utf-8")) % dim
    sign = 1.0 if (zlib.crc32(("s:" + token).encode("utf-8")) & 1) == 0 else -1.0
    features[row, bucket] += float(weight) * sign


def _hashed_name_features(id2firm, user_cnt, comp_cnt, dim=256):
    features = np.zeros((comp_cnt, dim), dtype=np.float32)
    if not id2firm or dim <= 0:
        return features
    for raw_id, name in id2firm.items():
        try:
            company_id = int(raw_id)
        except (TypeError, ValueError):
            continue
        local_id = company_id - user_cnt if company_id >= user_cnt else company_id
        if not (0 <= local_id < comp_cnt):
            continue
        for gram in _name_ngrams(name):
            bucket = zlib.crc32(gram.encode("utf-8")) % dim
            sign = 1.0 if (zlib.crc32(("s:" + gram).encode("utf-8")) & 1) == 0 else -1.0
            features[local_id, bucket] += sign
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    return features / np.maximum(norms, 1e-6)


def _hashed_institution_features(mappings, user_cnt, comp_cnt, dim=256):
    features = np.zeros((comp_cnt, dim), dtype=np.float32)
    if dim <= 0 or not isinstance(mappings, dict):
        return features

    firm2id = mappings.get("firm2id", {}) or {}
    id2firm = mappings.get("id2firm", {}) or {}
    org_meta = mappings.get("org_meta", {}) or {}
    if not firm2id:
        return _hashed_name_features(id2firm, user_cnt, comp_cnt, dim)

    source_counts = Counter()
    type_counts = Counter()
    rows_with_meta = 0
    for org_key, global_id in firm2id.items():
        try:
            company_id = int(global_id)
        except (TypeError, ValueError):
            continue
        local_id = company_id - user_cnt if company_id >= user_cnt else company_id
        if not (0 <= local_id < comp_cnt):
            continue

        meta = org_meta.get(org_key, {}) if isinstance(org_meta, dict) else {}
        display_name = str(meta.get("org_name") or id2firm.get(company_id) or org_key)
        country = _clean_meta_text(meta.get("org_country", "")).upper()
        region = _clean_meta_text(meta.get("org_region", ""))
        city = _clean_meta_text(meta.get("org_city", ""))
        source = _clean_meta_text(meta.get("org_source", "")).upper()
        org_id = str(meta.get("org_id") or "").strip().lower()
        if not source and isinstance(org_key, str) and ":" in org_key:
            source = _clean_meta_text(org_key.split(":", 1)[0]).upper()
        org_type = _infer_org_type(display_name)

        if meta:
            rows_with_meta += 1
        source_counts[source or "NAME_ONLY"] += 1
        type_counts[org_type] += 1

        for gram in _name_ngrams(display_name):
            _add_hashed_feature(features, local_id, f"name:{gram}", dim, weight=1.0)
        _add_hashed_feature(features, local_id, f"type:{org_type}", dim, weight=2.0)
        _add_hashed_feature(features, local_id, f"source:{source or 'NAME_ONLY'}", dim, weight=1.5)
        if country:
            _add_hashed_feature(features, local_id, f"country:{country}", dim, weight=1.5)
            _add_hashed_feature(features, local_id, f"type_country:{org_type}:{country}", dim, weight=1.0)
        if region:
            _add_hashed_feature(features, local_id, f"region:{country}:{region}", dim, weight=0.9)
        if city:
            _add_hashed_feature(features, local_id, f"city:{country}:{city}", dim, weight=1.1)
        if org_id:
            _add_hashed_feature(features, local_id, "has_disambiguated_org_id", dim, weight=1.0)
            if source:
                _add_hashed_feature(features, local_id, f"id_source:{source}", dim, weight=1.0)

    norms = np.linalg.norm(features, axis=1, keepdims=True)
    features = features / np.maximum(norms, 1e-6)
    print(
        "Institution metadata features: "
        f"rows={rows_with_meta:,}/{comp_cnt:,}, dim={dim}, "
        f"sources={dict(source_counts.most_common(6))}, "
        f"types={dict(type_counts.most_common(6))}"
    )
    return features


def _load_company_name_features(data_dir, user_cnt, comp_cnt, dim=256, feature_mode="metadata"):
    mapping_path = os.path.join(data_dir, "mappings.pickle")
    if not os.path.exists(mapping_path) or dim <= 0:
        return None
    try:
        with open(mapping_path, "rb") as f:
            mappings = pickle.load(f)
    except Exception as exc:
        print(f"Warning: failed to load company mappings from {mapping_path}: {exc}")
        return None
    id2firm = mappings.get("id2firm", {}) if isinstance(mappings, dict) else {}
    if feature_mode == "name":
        return _hashed_name_features(id2firm, user_cnt, comp_cnt, dim)
    return _hashed_institution_features(mappings, user_cnt, comp_cnt, dim)


def _hashed_text_features_by_id(text_by_id, row_count, dim=256):
    features = np.zeros((row_count, dim), dtype=np.float32)
    if dim <= 0:
        return features
    for raw_id, text in text_by_id.items():
        try:
            row = int(raw_id)
        except (TypeError, ValueError):
            continue
        if not (0 <= row < row_count):
            continue
        grams = _name_ngrams(text)
        for gram in grams:
            _add_hashed_feature(features, row, f"job:{gram}", dim, weight=1.0)
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    return features / np.maximum(norms, 1e-6)


def _load_mappings(data_dir):
    mapping_path = os.path.join(data_dir, "mappings.pickle")
    if not os.path.exists(mapping_path):
        return {}
    try:
        with open(mapping_path, "rb") as f:
            mappings = pickle.load(f)
        return mappings if isinstance(mappings, dict) else {}
    except Exception as exc:
        print(f"Warning: failed to load mappings from {mapping_path}: {exc}")
        return {}


def _load_job_text_features(data_dir, job_cnt, dim=256):
    if dim <= 0:
        return None
    mappings = _load_mappings(data_dir)
    if not mappings:
        return None
    stored = mappings.get("job_text_features")
    if stored is not None:
        arr = np.asarray(stored, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[0] == job_cnt:
            if arr.shape[1] == dim:
                return arr
            if arr.shape[1] > dim:
                return arr[:, :dim].copy()
            padded = np.zeros((job_cnt, dim), dtype=np.float32)
            padded[:, : arr.shape[1]] = arr
            return padded
    id2title = mappings.get("id2title", {}) or {}
    if not id2title:
        return None
    return _hashed_text_features_by_id(id2title, job_cnt, dim)


def _build_job_to_stage(data_dir, job_cnt, stage_cnt, job_aux):
    mappings = _load_mappings(data_dir)
    stage2id = (job_aux.get("stage2id") or mappings.get("stage2id") or {}) if isinstance(job_aux, dict) else {}
    id2title = mappings.get("id2title", {}) if isinstance(mappings, dict) else {}
    role_to_stage = mappings.get("role_to_stage", {}) if isinstance(mappings, dict) else {}
    job_mode = str(mappings.get("job_mode", job_aux.get("primary_job_mode", "role")) if isinstance(job_aux, dict) else "role")
    if stage_cnt <= 0 or not stage2id or not id2title:
        return None

    result = np.full(job_cnt, -1, dtype=np.int64)
    for raw_jid, raw_label in id2title.items():
        try:
            jid = int(raw_jid)
        except (TypeError, ValueError):
            continue
        if not (0 <= jid < job_cnt):
            continue
        label = str(raw_label)
        if job_mode == "stage":
            stage = label
        elif job_mode == "stage_field":
            stage = label.split("__", 1)[0]
        else:
            role = label.split("__", 1)[0]
            stage = role_to_stage.get(role, role_to_stage.get(label, "industry_other"))
        if stage in stage2id:
            result[jid] = int(stage2id[stage])
    return result if np.any(result >= 0) else None


def _load_job_aux(data_dir):
    path = os.path.join(data_dir, "job_aux.pickle")
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "rb") as f:
            payload = pickle.load(f)
        data = payload.get("data", payload) if isinstance(payload, dict) else {}
        return data if isinstance(data, dict) else {}
    except Exception as exc:
        print(f"Warning: failed to load auxiliary job labels from {path}: {exc}")
        return {}


def load_dat_tgn_sequences(data_dir, train_until=None, expand_duration=False, company_name_dim=256, job_text_dim=0):
    _numpy_pickle_compat()
    with open(os.path.join(data_dir, "train_data.pickle"), "rb") as f:
        train = pickle.load(f)["data"]
    with open(os.path.join(data_dir, "test_data.pickle"), "rb") as f:
        test = pickle.load(f)["data"]

    user_cnt, comp_cnt, job_cnt, time_cnt, train_job, train_comp, train_dur, train_start, _ = train
    user_future_companies, user_future_jobs, test_user_seed = test
    job_aux = _load_job_aux(data_dir)
    train_field = job_aux.get("train_field", {}) or {}
    train_stage = job_aux.get("train_stage", {}) or {}
    train_role_confidence = job_aux.get("train_role_confidence", {}) or {}
    user_future_fields = job_aux.get("future_fields", {}) or {}
    user_future_stages = job_aux.get("future_stages", {}) or {}
    field_cnt = int(job_aux.get("field_cnt", 0) or 0)
    stage_cnt = int(job_aux.get("stage_cnt", 0) or 0)
    if train_until is None:
        train_until = min(t for _, t in test_user_seed) - 1

    histories = {}
    field_histories = {}
    stage_histories = {}
    label_weight_histories = {}
    comp_freq = np.zeros(comp_cnt, dtype=np.float32)
    job_freq = np.zeros(job_cnt, dtype=np.float32)
    field_freq = np.zeros(field_cnt, dtype=np.float32)
    stage_freq = np.zeros(stage_cnt, dtype=np.float32)
    expanded_event_count = 0
    for uid, comps in train_comp.items():
        jobs = train_job.get(uid, [])
        starts = train_start.get(uid, [])
        durs = train_dur.get(uid, [1] * len(comps))
        raw_fields = train_field.get(uid)
        has_fields = (
            field_cnt > 0
            and isinstance(raw_fields, (list, tuple))
            and len(raw_fields) == len(comps)
        )
        raw_stages = train_stage.get(uid)
        has_stages = (
            stage_cnt > 0
            and isinstance(raw_stages, (list, tuple))
            and len(raw_stages) == len(comps)
        )
        raw_weights = train_role_confidence.get(uid)
        has_weights = isinstance(raw_weights, (list, tuple)) and len(raw_weights) == len(comps)
        fields = raw_fields if has_fields else [None] * len(comps)
        stages = raw_stages if has_stages else [None] * len(comps)
        weights = raw_weights if has_weights else [1.0] * len(comps)
        seq = []
        field_seq = []
        stage_seq = []
        weight_seq = []
        prev_t = None
        rows = sorted(zip(comps, jobs, starts, durs, fields, stages, weights), key=lambda x: x[2])
        for c, j, t, dur, field_id, stage_id, label_weight in rows:
            if t <= train_until:
                c_local = c - user_cnt if c >= user_cnt else c
                if 0 <= c_local < comp_cnt and 0 <= j < job_cnt:
                    gap = 0 if prev_t is None else max(int(t) - int(prev_t), 0)
                    dur = max(int(dur), 1)
                    field_local = int(field_id) if field_id is not None else -1
                    valid_field = 0 <= field_local < field_cnt
                    stage_local = int(stage_id) if stage_id is not None else -1
                    valid_stage = 0 <= stage_local < stage_cnt
                    label_weight = float(label_weight)
                    if not np.isfinite(label_weight):
                        label_weight = 1.0
                    label_weight = max(0.05, min(label_weight, 1.0))
                    if expand_duration:
                        for offset in range(dur + 1):
                            event_t = int(t) + offset
                            if event_t > train_until:
                                break
                            seq.append((int(c_local), int(j), event_t, offset + 1, gap))
                            if valid_field:
                                field_seq.append(field_local)
                            if valid_stage:
                                stage_seq.append(stage_local)
                            weight_seq.append(label_weight)
                            comp_freq[int(c_local)] += 1.0
                            job_freq[int(j)] += 1.0
                            if valid_field:
                                field_freq[field_local] += 1.0
                            if valid_stage:
                                stage_freq[stage_local] += 1.0
                            expanded_event_count += 1
                    else:
                        seq.append((int(c_local), int(j), int(t), dur, gap))
                        if valid_field:
                            field_seq.append(field_local)
                        if valid_stage:
                            stage_seq.append(stage_local)
                        weight_seq.append(label_weight)
                        comp_freq[int(c_local)] += 1.0
                        job_freq[int(j)] += 1.0
                        if valid_field:
                            field_freq[field_local] += 1.0
                        if valid_stage:
                            stage_freq[stage_local] += 1.0
            prev_t = t
        if seq:
            histories[int(uid)] = seq
            if field_cnt > 0 and len(field_seq) == len(seq):
                field_histories[int(uid)] = field_seq
            if stage_cnt > 0 and len(stage_seq) == len(seq):
                stage_histories[int(uid)] = stage_seq
            if len(weight_seq) == len(seq):
                label_weight_histories[int(uid)] = weight_seq

    test_users = [int(uid) for uid, _ in test_user_seed if int(uid) in histories]
    company_feature_mode = os.environ.get("DAT_TGN_COMPANY_FEATURE_MODE", "metadata").strip().lower()
    company_name_features = _load_company_name_features(
        data_dir, int(user_cnt), int(comp_cnt), company_name_dim, company_feature_mode
    )
    job_text_features = _load_job_text_features(data_dir, int(job_cnt), int(job_text_dim))
    job_to_stage = _build_job_to_stage(data_dir, int(job_cnt), stage_cnt, job_aux)
    comp_seen_mask = comp_freq > 0
    job_seen_mask = job_freq > 0
    job_transition_counts = np.zeros((job_cnt, job_cnt), dtype=np.float32)
    for seq in histories.values():
        for (_, prev_j, _, _, _), (_, next_j, _, _, _) in zip(seq[:-1], seq[1:]):
            if 0 <= prev_j < job_cnt and 0 <= next_j < job_cnt:
                job_transition_counts[int(prev_j), int(next_j)] += 1.0
    job_transition_prior = np.zeros_like(job_transition_counts)
    alpha = 0.1
    for row in range(job_cnt):
        total = float(job_transition_counts[row].sum())
        if total > 0:
            probs = (job_transition_counts[row] + alpha) / (total + alpha * job_cnt)
            logits = np.log(probs).astype(np.float32)
            job_transition_prior[row] = logits - float(logits.mean())
    return {
        "user_cnt": int(user_cnt),
        "comp_cnt": int(comp_cnt),
        "job_cnt": int(job_cnt),
        "time_cnt": int(time_cnt),
        "train_until": int(train_until),
        "histories": histories,
        "future_companies": user_future_companies,
        "future_jobs": user_future_jobs,
        "future_fields": user_future_fields,
        "future_stages": user_future_stages,
        "test_users": test_users,
        "user_id_offset": int(user_cnt),
        "comp_freq": comp_freq,
        "job_freq": job_freq,
        "job_transition_prior": job_transition_prior,
        "field_cnt": field_cnt,
        "field_freq": field_freq,
        "stage_cnt": stage_cnt,
        "stage_freq": stage_freq,
        "field_histories": field_histories,
        "stage_histories": stage_histories,
        "label_weight_histories": label_weight_histories,
        "field_aux_available": field_cnt > 0 and bool(field_histories),
        "stage_aux_available": stage_cnt > 0 and bool(stage_histories),
        "comp_seen_mask": comp_seen_mask,
        "job_seen_mask": job_seen_mask,
        "company_name_features": company_name_features,
        "company_name_dim": int(company_name_dim) if company_name_features is not None else 0,
        "company_feature_mode": company_feature_mode if company_name_features is not None else "none",
        "job_text_features": job_text_features,
        "job_text_dim": int(job_text_dim) if job_text_features is not None else 0,
        "job_to_stage": job_to_stage,
        "expanded_event_count": int(expanded_event_count),
        "expand_duration": bool(expand_duration),
    }


def _topk_tables(row_count, counters, topk):
    ids = np.full((row_count, topk), -1, dtype=np.int64)
    scores = np.zeros((row_count, topk), dtype=np.float32)
    if topk <= 0:
        return ids, scores
    for key, counter in counters.items():
        key = int(key)
        if not (0 <= key < row_count) or not counter:
            continue
        items = counter.most_common(topk)
        vals = np.asarray([np.log1p(v) for _, v in items], dtype=np.float32)
        max_val = float(vals.max()) if vals.size else 0.0
        if max_val > 0.0:
            vals = vals / max_val
        for col, ((item_id, _), score) in enumerate(zip(items, vals)):
            ids[key, col] = int(item_id)
            scores[key, col] = float(score)
    return ids, scores


def _dict_topk_tables(row_count, values_by_row, topk):
    ids = np.full((row_count, topk), -1, dtype=np.int64)
    scores = np.zeros((row_count, topk), dtype=np.float32)
    if topk <= 0:
        return ids, scores
    for key, values in values_by_row.items():
        key = int(key)
        if not (0 <= key < row_count) or not values:
            continue
        items = sorted(values.items(), key=lambda x: x[1], reverse=True)[:topk]
        vals = np.asarray([v for _, v in items], dtype=np.float32)
        max_val = float(vals.max()) if vals.size else 0.0
        if max_val > 0.0:
            vals = vals / max_val
        for col, ((item_id, _), score) in enumerate(zip(items, vals)):
            ids[key, col] = int(item_id)
            scores[key, col] = float(score)
    return ids, scores


def build_structured_priors(data, topk=64, user_topk=16, decay=0.85):
    """Build sparse EdgeBank/Markov priors for DAT-TGN logits."""
    histories = data["histories"]
    max_t = max((t for seq in histories.values() for _, _, t, _, _ in seq), default=data["train_until"])

    user_comp = defaultdict(dict)
    user_job = defaultdict(dict)
    comp_to_comp = defaultdict(Counter)
    job_to_comp = defaultdict(Counter)
    comp_to_job = defaultdict(Counter)
    job_to_job = defaultdict(Counter)

    for uid, seq in histories.items():
        for c, j, t, _, _ in seq:
            recency = 1.0 + float(decay ** max(max_t - int(t), 0))
            user_comp[uid][c] = max(user_comp[uid].get(c, 0.0), recency)
            user_job[uid][j] = max(user_job[uid].get(j, 0.0), recency)
        for (pc, pj, _, _, _), (c, j, _, _, _) in zip(seq[:-1], seq[1:]):
            comp_to_comp[pc][c] += 1
            job_to_comp[pj][c] += 1
            comp_to_job[pc][j] += 1
            job_to_job[pj][j] += 1

    uc_ids, uc_scores = _dict_topk_tables(data["user_cnt"], user_comp, user_topk)
    uj_ids, uj_scores = _dict_topk_tables(data["user_cnt"], user_job, user_topk)
    cc_ids, cc_scores = _topk_tables(data["comp_cnt"], comp_to_comp, topk)
    jc_ids, jc_scores = _topk_tables(data["job_cnt"], job_to_comp, topk)
    cj_ids, cj_scores = _topk_tables(data["comp_cnt"], comp_to_job, topk)
    jj_ids, jj_scores = _topk_tables(data["job_cnt"], job_to_job, topk)
    return {
        "user_comp_prior_ids": uc_ids,
        "user_comp_prior_scores": uc_scores,
        "user_job_prior_ids": uj_ids,
        "user_job_prior_scores": uj_scores,
        "comp_to_comp_prior_ids": cc_ids,
        "comp_to_comp_prior_scores": cc_scores,
        "job_to_comp_prior_ids": jc_ids,
        "job_to_comp_prior_scores": jc_scores,
        "comp_to_job_prior_ids": cj_ids,
        "comp_to_job_prior_scores": cj_scores,
        "job_to_job_prior_ids": jj_ids,
        "job_to_job_prior_scores": jj_scores,
    }


def save_run_config(out_dir, config):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "config.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2, sort_keys=True)
    return path


class CareerNextEventDataset(Dataset):
    def __init__(self, histories, max_len):
        self.items = []
        self.max_len = max_len
        for uid, seq in histories.items():
            for i in range(1, len(seq)):
                prefix = seq[max(0, i - max_len):i]
                target = seq[i]
                self.items.append((uid, prefix, target[0], target[1]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


class CareerNextEventWithFieldDataset(Dataset):
    def __init__(self, histories, field_histories, max_len):
        self.items = []
        self.max_len = max_len
        for uid, seq in histories.items():
            fields = field_histories.get(uid)
            if fields is None or len(fields) != len(seq):
                continue
            for i in range(1, len(seq)):
                prefix = seq[max(0, i - max_len):i]
                target = seq[i]
                self.items.append((uid, prefix, target[0], target[1], int(fields[i])))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


class CareerNextEventWithAuxDataset(Dataset):
    def __init__(self, histories, field_histories, stage_histories, label_weight_histories, max_len):
        self.items = []
        self.max_len = max_len
        for uid, seq in histories.items():
            fields = field_histories.get(uid)
            stages = stage_histories.get(uid)
            weights = label_weight_histories.get(uid)
            if fields is None or len(fields) != len(seq):
                fields = [-1] * len(seq)
            if stages is None or len(stages) != len(seq):
                stages = [-1] * len(seq)
            if weights is None or len(weights) != len(seq):
                weights = [1.0] * len(seq)
            for i in range(1, len(seq)):
                prefix = seq[max(0, i - max_len):i]
                target = seq[i]
                self.items.append((
                    uid, prefix, target[0], target[1],
                    int(fields[i]), int(stages[i]), float(weights[i]),
                ))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


class HorizonAwareEventDataset(Dataset):
    def __init__(self, histories, max_len, horizon=1):
        self.items = []
        self.max_len = max_len
        self.horizon = max(int(horizon), 1)
        for uid, seq in histories.items():
            for i, target in enumerate(seq):
                cutoff_t = int(target[2]) - self.horizon
                prefix_end = i
                while prefix_end > 0 and int(seq[prefix_end - 1][2]) > cutoff_t:
                    prefix_end -= 1
                if prefix_end <= 0:
                    continue
                prefix = seq[max(0, prefix_end - max_len):prefix_end]
                self.items.append((uid, prefix, target[0], target[1]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


class HorizonAwareEventWithFieldDataset(Dataset):
    def __init__(self, histories, field_histories, max_len, horizon=1):
        self.items = []
        self.max_len = max_len
        self.horizon = max(int(horizon), 1)
        for uid, seq in histories.items():
            fields = field_histories.get(uid)
            if fields is None or len(fields) != len(seq):
                continue
            for i, target in enumerate(seq):
                cutoff_t = int(target[2]) - self.horizon
                prefix_end = i
                while prefix_end > 0 and int(seq[prefix_end - 1][2]) > cutoff_t:
                    prefix_end -= 1
                if prefix_end <= 0:
                    continue
                prefix = seq[max(0, prefix_end - max_len):prefix_end]
                self.items.append((uid, prefix, target[0], target[1], int(fields[i])))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


class HorizonAwareEventWithAuxDataset(Dataset):
    def __init__(self, histories, field_histories, stage_histories, label_weight_histories, max_len, horizon=1):
        self.items = []
        self.max_len = max_len
        self.horizon = max(int(horizon), 1)
        for uid, seq in histories.items():
            fields = field_histories.get(uid)
            stages = stage_histories.get(uid)
            weights = label_weight_histories.get(uid)
            if fields is None or len(fields) != len(seq):
                fields = [-1] * len(seq)
            if stages is None or len(stages) != len(seq):
                stages = [-1] * len(seq)
            if weights is None or len(weights) != len(seq):
                weights = [1.0] * len(seq)
            for i, target in enumerate(seq):
                cutoff_t = int(target[2]) - self.horizon
                prefix_end = i
                while prefix_end > 0 and int(seq[prefix_end - 1][2]) > cutoff_t:
                    prefix_end -= 1
                if prefix_end <= 0:
                    continue
                prefix = seq[max(0, prefix_end - max_len):prefix_end]
                self.items.append((
                    uid, prefix, target[0], target[1],
                    int(fields[i]), int(stages[i]), float(weights[i]),
                ))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


class HorizonAwareMultiLabelEventDataset(Dataset):
    def __init__(self, histories, field_histories, stage_histories, label_weight_histories, max_len, horizon=1):
        self.items = []
        self.max_len = max_len
        self.horizon = max(int(horizon), 1)
        for uid, seq in histories.items():
            fields = field_histories.get(uid)
            stages = stage_histories.get(uid)
            weights = label_weight_histories.get(uid)
            if fields is None or len(fields) != len(seq):
                fields = [-1] * len(seq)
            if stages is None or len(stages) != len(seq):
                stages = [-1] * len(seq)
            if weights is None or len(weights) != len(seq):
                weights = [1.0] * len(seq)

            by_time = defaultdict(list)
            for idx, event in enumerate(seq):
                by_time[int(event[2])].append(idx)
            times = sorted(by_time)
            for target_t in times:
                cutoff_t = int(target_t) - self.horizon
                prefix_end = 0
                while prefix_end < len(seq) and int(seq[prefix_end][2]) <= cutoff_t:
                    prefix_end += 1
                if prefix_end <= 0:
                    continue
                prefix = seq[max(0, prefix_end - max_len):prefix_end]
                idxs = by_time[target_t]
                target_cs = sorted({int(seq[i][0]) for i in idxs})
                target_js = sorted({int(seq[i][1]) for i in idxs})
                target_fields = sorted({int(fields[i]) for i in idxs if int(fields[i]) >= 0})
                target_stages = sorted({int(stages[i]) for i in idxs if int(stages[i]) >= 0})
                label_weight = float(np.mean([float(weights[i]) for i in idxs])) if idxs else 1.0
                self.items.append((
                    uid, prefix, target_cs, target_js,
                    target_fields, target_stages, max(0.05, min(label_weight, 1.0)),
                ))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def collate_events(batch):
    lengths = torch.tensor([len(x[1]) for x in batch], dtype=torch.long)
    max_len = int(lengths.max().item())
    users = torch.tensor([x[0] for x in batch], dtype=torch.long)
    comps = torch.zeros(len(batch), max_len, dtype=torch.long)
    jobs = torch.zeros(len(batch), max_len, dtype=torch.long)
    durs = torch.ones(len(batch), max_len, dtype=torch.float)
    gaps = torch.zeros(len(batch), max_len, dtype=torch.float)
    target_c = torch.tensor([x[2] for x in batch], dtype=torch.long)
    target_j = torch.tensor([x[3] for x in batch], dtype=torch.long)

    for row, (_, prefix, _, _) in enumerate(batch):
        for col, (c, j, _, dur, gap) in enumerate(prefix):
            comps[row, col] = c
            jobs[row, col] = j
            durs[row, col] = float(dur)
            gaps[row, col] = float(gap)
    return users, comps, jobs, durs, gaps, lengths, target_c, target_j


def collate_events_with_field(batch):
    base = [(uid, prefix, target_c, target_j) for uid, prefix, target_c, target_j, _ in batch]
    users, comps, jobs, durs, gaps, lengths, target_c, target_j = collate_events(base)
    target_field = torch.tensor([x[4] for x in batch], dtype=torch.long)
    return users, comps, jobs, durs, gaps, lengths, target_c, target_j, target_field


def collate_events_with_aux(batch):
    base = [(uid, prefix, target_c, target_j) for uid, prefix, target_c, target_j, _, _, _ in batch]
    users, comps, jobs, durs, gaps, lengths, target_c, target_j = collate_events(base)
    target_field = torch.tensor([x[4] for x in batch], dtype=torch.long)
    target_stage = torch.tensor([x[5] for x in batch], dtype=torch.long)
    label_weight = torch.tensor([x[6] for x in batch], dtype=torch.float32)
    return users, comps, jobs, durs, gaps, lengths, target_c, target_j, target_field, target_stage, label_weight


def _pad_id_lists(values):
    max_count = max((len(v) for v in values), default=0)
    if max_count <= 0:
        return torch.full((len(values), 1), -1, dtype=torch.long)
    out = torch.full((len(values), max_count), -1, dtype=torch.long)
    for row, ids in enumerate(values):
        if ids:
            out[row, :len(ids)] = torch.tensor(ids, dtype=torch.long)
    return out


def collate_multilabel_events(batch):
    first_targets = [(x[2][0] if x[2] else 0, x[3][0] if x[3] else 0) for x in batch]
    base = [(x[0], x[1], first_targets[i][0], first_targets[i][1]) for i, x in enumerate(batch)]
    users, comps, jobs, durs, gaps, lengths, target_c, target_j = collate_events(base)
    target_cs = _pad_id_lists([x[2] for x in batch])
    target_js = _pad_id_lists([x[3] for x in batch])
    target_fields = _pad_id_lists([x[4] for x in batch])
    target_stages = _pad_id_lists([x[5] for x in batch])
    label_weight = torch.tensor([x[6] for x in batch], dtype=torch.float32)
    return (
        users, comps, jobs, durs, gaps, lengths,
        target_c, target_j, target_cs, target_js, target_fields, target_stages, label_weight,
    )


class Time2Vec(nn.Module):
    def __init__(self, out_dim):
        super().__init__()
        self.linear = nn.Linear(1, 1)
        self.periodic = nn.Linear(1, max(out_dim - 1, 1))
        self.out_dim = out_dim

    def forward(self, x):
        x = torch.log1p(x.float()).view(-1, 1)
        if self.out_dim == 1:
            return self.linear(x)
        return torch.cat([self.linear(x), torch.sin(self.periodic(x))], dim=-1)


class DurationAwareTernaryTGN(nn.Module):
    """A practical DAT-TGN implementation for batched career sequences.

    The model replaces snapshot graph convolution with event messages and GRU
    memory updates. For each observed event (u, p, c, t, duration, gap), it
    updates the user memory and an event-local company memory, then attends over
    temporal event states before predicting the next company and job.
    """

    def __init__(self, user_cnt, comp_cnt, job_cnt, emb_dim=128, time_dim=None, attn_heads=4, triple_neg=5,
                 dropout=0.1, company_name_dim=256, use_company_name=True,
                 use_graph_attention=True, use_structured_logits=True, field_cnt=0,
                 stage_cnt=0, job_text_dim=0, use_job_transition=False,
                 use_duration_time=True, use_temporal_attention=True,
                 use_ternary_fusion=True, contrast_temperature=0.2,
                 graph_backbone="tgn", graph_layers=2):
        super().__init__()
        time_dim = time_dim or max(8, emb_dim // 4)
        self.user_cnt = user_cnt
        self.comp_cnt = comp_cnt
        self.job_cnt = job_cnt
        self.field_cnt = int(field_cnt or 0)
        self.stage_cnt = int(stage_cnt or 0)
        self.emb_dim = emb_dim
        self.triple_neg = triple_neg
        self.use_company_name = bool(use_company_name and company_name_dim > 0)
        self.company_name_dim = int(company_name_dim) if self.use_company_name else 0
        self.job_text_dim = int(job_text_dim or 0)
        self.use_graph_attention = bool(use_graph_attention)
        self.use_structured_logits = bool(use_structured_logits)
        self.use_job_transition = bool(use_job_transition)
        self.use_duration_time = bool(use_duration_time)
        self.use_temporal_attention = bool(use_temporal_attention)
        self.use_ternary_fusion = bool(use_ternary_fusion)
        self.contrast_temperature = max(float(contrast_temperature), 1e-6)
        self.graph_backbone = str(graph_backbone or "tgn").strip().lower()
        if self.graph_backbone in {"graphsage", "sage"}:
            self.graph_backbone = "sage"
        if self.graph_backbone not in {"tgn", "gcn", "sage", "gat"}:
            raise ValueError(
                f"graph_backbone must be one of tgn/gcn/sage/gat, got {graph_backbone!r}"
            )
        self.graph_layers = max(1, int(graph_layers or 1))

        self.user_emb = nn.Embedding(user_cnt, emb_dim)
        self.comp_emb = nn.Embedding(comp_cnt, emb_dim)
        self.job_emb = nn.Embedding(job_cnt, emb_dim)
        self.field_emb = nn.Embedding(self.field_cnt, emb_dim) if self.field_cnt > 0 else None
        self.stage_emb = nn.Embedding(self.stage_cnt, emb_dim) if self.stage_cnt > 0 else None
        self.user_bias = nn.Parameter(torch.zeros(user_cnt))
        self.comp_bias = nn.Parameter(torch.zeros(comp_cnt))
        self.job_bias = nn.Parameter(torch.zeros(job_cnt))
        self.field_bias = nn.Parameter(torch.zeros(self.field_cnt)) if self.field_cnt > 0 else None
        self.stage_bias = nn.Parameter(torch.zeros(self.stage_cnt)) if self.stage_cnt > 0 else None
        self.register_buffer("comp_prior", torch.zeros(comp_cnt))
        self.register_buffer("job_prior", torch.zeros(job_cnt))
        self.prior_scale = nn.Parameter(torch.tensor(0.2))
        self.user_comp_prior_scale = nn.Parameter(torch.tensor(0.8))
        self.trans_comp_prior_scale = nn.Parameter(torch.tensor(0.6))
        self.user_job_prior_scale = nn.Parameter(torch.tensor(0.4))
        self.trans_job_prior_scale = nn.Parameter(torch.tensor(0.3))
        self.history_comp_residual_scale = nn.Parameter(torch.tensor(
            float(os.environ.get("DAT_TGN_HISTORY_COMP_SCALE_INIT", "-5.0"))
        ))
        self.history_job_residual_scale = nn.Parameter(torch.tensor(
            float(os.environ.get("DAT_TGN_HISTORY_JOB_SCALE_INIT", "-5.0"))
        ))
        self.history_memory_decay = float(os.environ.get("DAT_TGN_HISTORY_MEMORY_DECAY", "0.85"))
        self.register_buffer("user_comp_prior_ids", torch.empty(0, 0, dtype=torch.long), persistent=False)
        self.register_buffer("user_comp_prior_scores", torch.empty(0, 0), persistent=False)
        self.register_buffer("user_job_prior_ids", torch.empty(0, 0, dtype=torch.long), persistent=False)
        self.register_buffer("user_job_prior_scores", torch.empty(0, 0), persistent=False)
        self.register_buffer("comp_to_comp_prior_ids", torch.empty(0, 0, dtype=torch.long), persistent=False)
        self.register_buffer("comp_to_comp_prior_scores", torch.empty(0, 0), persistent=False)
        self.register_buffer("job_to_comp_prior_ids", torch.empty(0, 0, dtype=torch.long), persistent=False)
        self.register_buffer("job_to_comp_prior_scores", torch.empty(0, 0), persistent=False)
        self.register_buffer("comp_to_job_prior_ids", torch.empty(0, 0, dtype=torch.long), persistent=False)
        self.register_buffer("comp_to_job_prior_scores", torch.empty(0, 0), persistent=False)
        self.register_buffer("job_to_job_prior_ids", torch.empty(0, 0, dtype=torch.long), persistent=False)
        self.register_buffer("job_to_job_prior_scores", torch.empty(0, 0), persistent=False)
        self.register_buffer("comp_seen_mask", torch.empty(0, dtype=torch.bool), persistent=False)
        self.register_buffer(
            "company_name_features",
            torch.empty(0, self.company_name_dim if self.company_name_dim > 0 else 0),
            persistent=False,
        )
        self.register_buffer(
            "job_text_features",
            torch.empty(0, self.job_text_dim if self.job_text_dim > 0 else 0),
            persistent=False,
        )
        self.register_buffer("job_to_stage", torch.empty(0, dtype=torch.long), persistent=False)
        self.register_buffer("job_transition_prior", torch.zeros(job_cnt, job_cnt), persistent=False)
        if self.use_company_name:
            self.company_name_project = nn.Sequential(
                nn.Linear(self.company_name_dim, emb_dim),
                nn.LayerNorm(emb_dim),
                nn.Tanh(),
            )
            self.company_name_scale = nn.Parameter(torch.tensor(0.2))
        else:
            self.company_name_project = None
            self.company_name_scale = None
        if self.job_text_dim > 0:
            self.job_text_project = nn.Sequential(
                nn.Linear(self.job_text_dim, emb_dim),
                nn.LayerNorm(emb_dim),
                nn.Tanh(),
            )
            self.job_text_scale = nn.Parameter(torch.tensor(0.2))
        else:
            self.job_text_project = None
            self.job_text_scale = None

        self.dur_t2v = Time2Vec(time_dim)
        self.gap_t2v = Time2Vec(time_dim)
        self.time_project = nn.Sequential(nn.Linear(time_dim * 2, emb_dim), nn.Tanh())

        self.pos_gate_u = nn.Sequential(
            nn.Linear(emb_dim * 3, emb_dim),
            nn.Sigmoid(),
        )
        self.pos_gate_c = nn.Sequential(
            nn.Linear(emb_dim * 3, emb_dim),
            nn.Sigmoid(),
        )
        self.msg_base_u = nn.Linear(emb_dim * 3, emb_dim)
        self.msg_base_c = nn.Linear(emb_dim * 3, emb_dim)
        self.msg_refine_u = nn.Sequential(
            nn.LayerNorm(emb_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(emb_dim, emb_dim),
        )
        self.msg_refine_c = nn.Sequential(
            nn.LayerNorm(emb_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(emb_dim, emb_dim),
        )
        self.user_memory_update = nn.GRUCell(emb_dim, emb_dim)
        self.comp_memory_update = nn.GRUCell(emb_dim, emb_dim)

        heads = max(1, min(attn_heads, emb_dim))
        while emb_dim % heads != 0:
            heads -= 1
        self.temporal_attn = nn.MultiheadAttention(emb_dim, heads, batch_first=True)
        self.relative_t2v = Time2Vec(time_dim)
        self.relative_time_project = nn.Sequential(nn.Linear(time_dim, emb_dim), nn.Tanh())
        self.temporal_query_project = nn.Sequential(
            nn.Linear(emb_dim * 2, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.Tanh(),
        )
        self.temporal_kv_project = nn.Sequential(
            nn.Linear(emb_dim * 3, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.Tanh(),
        )
        self.attn_norm = nn.LayerNorm(emb_dim)
        self.graph_query = nn.Sequential(nn.Linear(emb_dim * 3, emb_dim), nn.Tanh())
        self.graph_comp_attn = nn.MultiheadAttention(emb_dim, heads, batch_first=True)
        self.graph_job_attn = nn.MultiheadAttention(emb_dim, heads, batch_first=True)
        self.graph_user_norm = nn.LayerNorm(emb_dim)
        self.graph_comp_norm = nn.LayerNorm(emb_dim)
        self.graph_job_norm = nn.LayerNorm(emb_dim)
        self.graph_user_gate = nn.Parameter(torch.tensor(-2.0))
        self.graph_comp_gate = nn.Parameter(torch.tensor(-2.0))
        self.graph_job_gate = nn.Parameter(torch.tensor(-2.0))

        self.static_event_project = nn.Sequential(
            nn.Linear(emb_dim * 3, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.static_graph_dropout = nn.Dropout(dropout)
        self.static_gcn_layers = nn.ModuleList([
            nn.Linear(emb_dim, emb_dim) for _ in range(self.graph_layers)
        ])
        self.static_gcn_user_norms = nn.ModuleList([
            nn.LayerNorm(emb_dim) for _ in range(self.graph_layers)
        ])
        self.static_gcn_event_norms = nn.ModuleList([
            nn.LayerNorm(emb_dim) for _ in range(self.graph_layers)
        ])
        self.static_sage_user_layers = nn.ModuleList([
            nn.Linear(emb_dim * 2, emb_dim) for _ in range(self.graph_layers)
        ])
        self.static_sage_event_layers = nn.ModuleList([
            nn.Linear(emb_dim * 2, emb_dim) for _ in range(self.graph_layers)
        ])
        self.static_sage_user_norms = nn.ModuleList([
            nn.LayerNorm(emb_dim) for _ in range(self.graph_layers)
        ])
        self.static_sage_event_norms = nn.ModuleList([
            nn.LayerNorm(emb_dim) for _ in range(self.graph_layers)
        ])
        self.static_gat_layers = nn.ModuleList([
            nn.MultiheadAttention(emb_dim, heads, batch_first=True) for _ in range(self.graph_layers)
        ])
        self.static_gat_ffn = nn.ModuleList([
            nn.Sequential(
                nn.Linear(emb_dim, emb_dim * 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(emb_dim * 2, emb_dim),
            )
            for _ in range(self.graph_layers)
        ])
        self.static_gat_attn_norms = nn.ModuleList([
            nn.LayerNorm(emb_dim) for _ in range(self.graph_layers)
        ])
        self.static_gat_ffn_norms = nn.ModuleList([
            nn.LayerNorm(emb_dim) for _ in range(self.graph_layers)
        ])
        self.static_user_norm = nn.LayerNorm(emb_dim)
        self.static_event_norm = nn.LayerNorm(emb_dim)

        self.fusion_logits = nn.Parameter(torch.zeros(3))
        self.comp_fusion_logits = nn.Parameter(torch.tensor([0.0, -1.5, 0.0]))
        self.job_fusion_logits = nn.Parameter(torch.tensor([0.0, 0.0, -1.5]))
        self.user_fusion_logits = nn.Parameter(torch.zeros(3))
        self.field_fusion_logits = nn.Parameter(torch.tensor([0.0, 0.0, -1.0])) if self.field_cnt > 0 else None
        self.comp_head = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(emb_dim, emb_dim))
        self.job_head = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(emb_dim, emb_dim))
        self.user_head = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(emb_dim, emb_dim))
        self.field_head = (
            nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(emb_dim, emb_dim))
            if self.field_cnt > 0 else None
        )
        self.stage_head = (
            nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(emb_dim, emb_dim))
            if self.stage_cnt > 0 else None
        )
        self.comp_from_user_head = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.ReLU(), nn.Linear(emb_dim, emb_dim))
        self.comp_from_comp_head = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.ReLU(), nn.Linear(emb_dim, emb_dim))
        self.comp_from_job_head = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.ReLU(), nn.Linear(emb_dim, emb_dim))
        self.job_from_user_head = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.ReLU(), nn.Linear(emb_dim, emb_dim))
        self.job_from_comp_head = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.ReLU(), nn.Linear(emb_dim, emb_dim))
        self.job_from_job_head = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.ReLU(), nn.Linear(emb_dim, emb_dim))
        self.comp_view_logits = nn.Parameter(torch.tensor([2.0, 0.0, -0.5, 0.0]))
        self.job_view_logits = nn.Parameter(torch.tensor([2.0, 0.0, 0.0, -0.5]))
        self.stage_fusion_logits = nn.Parameter(torch.tensor([0.0, 0.0, -0.5])) if self.stage_cnt > 0 else None
        self.stage_job_logit_scale = nn.Parameter(torch.tensor(0.3)) if self.stage_cnt > 0 else None
        self.job_transition_delta = nn.Parameter(torch.zeros(job_cnt, job_cnt))
        self.job_transition_prior_scale = nn.Parameter(torch.tensor(0.3))
        self.job_transition_logit_scale = nn.Parameter(torch.tensor(0.5))
        self.job_change_head = nn.Sequential(
            nn.Linear(emb_dim * 3, emb_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(emb_dim, 1),
        )
        self.job_change_logit_scale = nn.Parameter(torch.tensor(0.8))
        self.triple_score = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.ReLU(), nn.Linear(emb_dim, 1))

    def set_frequency_priors(self, comp_freq, job_freq):
        def build_prior(freq):
            freq = torch.as_tensor(freq, dtype=torch.float32)
            seen = freq > 0
            prior = torch.zeros_like(freq)
            if bool(seen.any()):
                values = torch.log1p(freq[seen])
                values = values - values.mean()
                prior[seen] = values / values.std().clamp_min(1e-6)
            return prior

        with torch.no_grad():
            self.comp_prior.copy_(build_prior(comp_freq))
            self.job_prior.copy_(build_prior(job_freq))

    def set_structured_priors(self, priors):
        device = self.comp_emb.weight.device
        for name, value in priors.items():
            dtype = torch.long if name.endswith("_ids") else torch.float32
            setattr(self, name, torch.as_tensor(value, dtype=dtype, device=device))

    def set_company_name_features(self, features):
        if not self.use_company_name or features is None:
            return
        tensor = torch.as_tensor(features, dtype=torch.float32, device=self.comp_emb.weight.device)
        if tensor.ndim != 2 or tensor.size(0) != self.comp_cnt or tensor.size(1) != self.company_name_dim:
            raise ValueError(
                f"company_name_features must be [{self.comp_cnt}, {self.company_name_dim}], got {tuple(tensor.shape)}"
            )
        self.company_name_features = tensor

    def set_job_text_features(self, features):
        if self.job_text_dim <= 0 or self.job_text_project is None or features is None:
            return
        tensor = torch.as_tensor(features, dtype=torch.float32, device=self.job_emb.weight.device)
        if tensor.ndim != 2 or tensor.size(0) != self.job_cnt or tensor.size(1) != self.job_text_dim:
            raise ValueError(
                f"job_text_features must be [{self.job_cnt}, {self.job_text_dim}], got {tuple(tensor.shape)}"
            )
        self.job_text_features = tensor

    def set_job_to_stage(self, job_to_stage):
        if self.stage_cnt <= 0 or job_to_stage is None:
            return
        tensor = torch.as_tensor(job_to_stage, dtype=torch.long, device=self.job_emb.weight.device)
        if tensor.numel() != self.job_cnt:
            raise ValueError(f"job_to_stage must have {self.job_cnt} entries, got {tensor.numel()}")
        self.job_to_stage = tensor

    def set_job_transition_prior(self, transition_prior):
        if transition_prior is None:
            return
        tensor = torch.as_tensor(transition_prior, dtype=torch.float32, device=self.job_emb.weight.device)
        if tensor.shape != (self.job_cnt, self.job_cnt):
            raise ValueError(
                f"job_transition_prior must be [{self.job_cnt}, {self.job_cnt}], got {tuple(tensor.shape)}"
            )
        self.job_transition_prior = tensor

    def set_company_seen_mask(self, mask):
        if mask is None:
            return
        tensor = torch.as_tensor(mask, dtype=torch.bool, device=self.comp_emb.weight.device)
        if tensor.numel() != self.comp_cnt:
            raise ValueError(f"comp_seen_mask must have {self.comp_cnt} entries, got {tensor.numel()}")
        self.comp_seen_mask = tensor

    def _apply_company_seen_mask(self, emb, company_ids=None):
        if self.comp_seen_mask.numel() == 0:
            return emb
        if company_ids is None:
            mask = self.comp_seen_mask.view(-1, 1).to(device=emb.device)
        else:
            mask = self.comp_seen_mask.index_select(0, company_ids.reshape(-1)).view(*company_ids.shape, 1)
            mask = mask.to(device=emb.device)
        return emb * mask.to(dtype=emb.dtype)

    def _has_company_name_features(self):
        return (
            self.use_company_name
            and self.company_name_project is not None
            and self.company_name_features.numel() > 0
        )

    def _has_job_text_features(self):
        return (
            self.job_text_dim > 0
            and self.job_text_project is not None
            and self.job_text_features.numel() > 0
        )

    def company_lookup(self, company_ids):
        emb = self._apply_company_seen_mask(self.comp_emb(company_ids), company_ids)
        if not self._has_company_name_features():
            return emb
        name_feat = self.company_name_features.index_select(0, company_ids.reshape(-1))
        name_emb = self.company_name_project(name_feat).view(*company_ids.shape, self.emb_dim)
        return emb + F.softplus(self.company_name_scale) * name_emb

    def company_representations(self):
        emb = self._apply_company_seen_mask(self.comp_emb.weight)
        if not self._has_company_name_features():
            return emb
        name_emb = self.company_name_project(self.company_name_features)
        return emb + F.softplus(self.company_name_scale) * name_emb

    def job_lookup(self, job_ids):
        emb = self.job_emb(job_ids)
        if not self._has_job_text_features():
            return emb
        text_feat = self.job_text_features.index_select(0, job_ids.reshape(-1))
        text_emb = self.job_text_project(text_feat).view(*job_ids.shape, self.emb_dim)
        return emb + F.softplus(self.job_text_scale) * text_emb

    def job_representations(self):
        emb = self.job_emb.weight
        if not self._has_job_text_features():
            return emb
        text_emb = self.job_text_project(self.job_text_features)
        return emb + F.softplus(self.job_text_scale) * text_emb

    def _select_prior_rows(self, ids_table, scores_table, row_keys):
        bsz = row_keys.size(0)
        if ids_table.numel() == 0 or scores_table.numel() == 0 or ids_table.size(1) == 0:
            empty_ids = torch.empty(bsz, 0, dtype=torch.long, device=row_keys.device)
            empty_scores = torch.empty(bsz, 0, dtype=torch.float32, device=row_keys.device)
            return empty_ids, empty_scores
        row_keys = row_keys.clamp(0, ids_table.size(0) - 1)
        ids = ids_table.index_select(0, row_keys).to(row_keys.device)
        scores = scores_table.index_select(0, row_keys).to(row_keys.device)
        return ids, scores

    def _attend_neighbors(self, query, neighbor_parts, kind):
        if not self.use_graph_attention or not neighbor_parts:
            return torch.zeros_like(query)
        id_parts = [part[0] for part in neighbor_parts if part[0].numel() > 0]
        score_parts = [part[1] for part in neighbor_parts if part[1].numel() > 0]
        if not id_parts:
            return torch.zeros_like(query)
        ids = torch.cat(id_parts, dim=1)
        scores = torch.cat(score_parts, dim=1)
        if ids.numel() == 0:
            return torch.zeros_like(query)

        valid = ids >= 0
        if not bool(valid.any()):
            return torch.zeros_like(query)

        safe_ids = ids.clamp_min(0)
        if kind == "company":
            values = self.company_lookup(safe_ids)
            attn = self.graph_comp_attn
        else:
            values = self.job_lookup(safe_ids)
            attn = self.graph_job_attn

        scores = scores.to(device=query.device, dtype=values.dtype).clamp_min(0.0)
        values = values * (1.0 + scores.unsqueeze(-1))

        no_neighbor = ~valid.any(dim=1)
        if bool(no_neighbor.any()):
            valid = valid.clone()
            values = values.clone()
            valid[no_neighbor, 0] = True
            values[no_neighbor, 0] = 0.0

        attended, _ = attn(
            query.unsqueeze(1),
            values,
            values,
            key_padding_mask=~valid,
        )
        context = attended.squeeze(1)
        if bool(no_neighbor.any()):
            context = context.masked_fill(no_neighbor.unsqueeze(-1), 0.0)
        return context

    def temporal_graph_context(self, users, dyn_u, last_c_emb, last_j_emb, last_c, last_j):
        if not self.use_graph_attention:
            zero = torch.zeros_like(dyn_u)
            return zero, zero
        query = self.graph_query(torch.cat([dyn_u, last_c_emb, last_j_emb], dim=-1))
        comp_context = self._attend_neighbors(
            query,
            [
                self._select_prior_rows(self.user_comp_prior_ids, self.user_comp_prior_scores, users),
                self._select_prior_rows(self.comp_to_comp_prior_ids, self.comp_to_comp_prior_scores, last_c),
                self._select_prior_rows(self.job_to_comp_prior_ids, self.job_to_comp_prior_scores, last_j),
            ],
            "company",
        )
        job_context = self._attend_neighbors(
            query,
            [
                self._select_prior_rows(self.user_job_prior_ids, self.user_job_prior_scores, users),
                self._select_prior_rows(self.comp_to_job_prior_ids, self.comp_to_job_prior_scores, last_c),
                self._select_prior_rows(self.job_to_job_prior_ids, self.job_to_job_prior_scores, last_j),
            ],
            "job",
        )
        return comp_context, job_context

    def _scatter_table_prior(self, logits, ids_table, scores_table, row_keys, scale):
        if ids_table.numel() == 0 or scores_table.numel() == 0:
            return logits
        if ids_table.size(0) == 0 or ids_table.size(1) == 0:
            return logits
        row_keys = row_keys.clamp(0, ids_table.size(0) - 1)
        ids = ids_table.index_select(0, row_keys).to(logits.device)
        scores = scores_table.index_select(0, row_keys).to(device=logits.device, dtype=logits.dtype)
        mask = ids >= 0
        if not bool(mask.any()):
            return logits
        add = scores * mask.to(scores.dtype) * F.softplus(scale).to(dtype=logits.dtype)
        return logits.scatter_add(1, ids.clamp_min(0), add)

    def add_structured_priors(self, comp_logits, job_logits, users, last_c, last_j):
        if not self.use_structured_logits:
            return comp_logits, job_logits
        comp_logits = self._scatter_table_prior(
            comp_logits, self.user_comp_prior_ids, self.user_comp_prior_scores, users, self.user_comp_prior_scale
        )
        comp_logits = self._scatter_table_prior(
            comp_logits, self.comp_to_comp_prior_ids, self.comp_to_comp_prior_scores, last_c, self.trans_comp_prior_scale
        )
        comp_logits = self._scatter_table_prior(
            comp_logits, self.job_to_comp_prior_ids, self.job_to_comp_prior_scores, last_j, self.trans_comp_prior_scale
        )
        job_logits = self._scatter_table_prior(
            job_logits, self.user_job_prior_ids, self.user_job_prior_scores, users, self.user_job_prior_scale
        )
        job_logits = self._scatter_table_prior(
            job_logits, self.comp_to_job_prior_ids, self.comp_to_job_prior_scores, last_c, self.trans_job_prior_scale
        )
        job_logits = self._scatter_table_prior(
            job_logits, self.job_to_job_prior_ids, self.job_to_job_prior_scores, last_j, self.trans_job_prior_scale
        )
        return comp_logits, job_logits

    def add_history_memory_residual(self, comp_logits, job_logits, comps, jobs, lengths):
        """Add a prefix-local EdgeBank-style memory branch to neural logits.

        The branch only uses the events present in the current prefix. It is
        especially important under DAT_TGN's filtered company ranking protocol:
        repeated-company labels need a strong direct memory signal, while other
        previously visited companies are filtered out when ranking new labels.
        """
        if comps.numel() == 0 or jobs.numel() == 0:
            return comp_logits, job_logits
        batch_size, seq_len = comps.shape
        device = comp_logits.device
        pos = torch.arange(seq_len, device=device).view(1, -1)
        lengths = lengths.to(device=device)
        valid = pos < lengths.view(-1, 1)
        recency = (lengths.view(-1, 1) - pos - 1).clamp_min(0).to(dtype=comp_logits.dtype)
        decay = max(min(float(self.history_memory_decay), 0.999), 0.0)
        weights = torch.pow(torch.tensor(decay, device=device, dtype=comp_logits.dtype), recency)
        weights = weights * valid.to(dtype=comp_logits.dtype)

        comp_memory = torch.zeros_like(comp_logits)
        comp_memory.scatter_add_(1, comps.to(device).clamp(0, self.comp_cnt - 1), weights)
        comp_memory = torch.log1p(comp_memory)
        comp_logits = comp_logits + F.softplus(self.history_comp_residual_scale).to(comp_logits.dtype) * comp_memory

        job_memory = torch.zeros_like(job_logits)
        job_memory.scatter_add_(1, jobs.to(device).clamp(0, self.job_cnt - 1), weights.to(dtype=job_logits.dtype))
        job_memory = torch.log1p(job_memory)
        job_logits = job_logits + F.softplus(self.history_job_residual_scale).to(job_logits.dtype) * job_memory
        return comp_logits, job_logits

    def encode_time(self, dur, gap):
        if not self.use_duration_time:
            return dur.new_zeros((*dur.shape, self.emb_dim))
        flat = torch.cat([self.dur_t2v(dur.reshape(-1)), self.gap_t2v(gap.reshape(-1))], dim=-1)
        return self.time_project(flat).view(*dur.shape, -1)

    def fusion_weights(self):
        return torch.softmax(self.fusion_logits, dim=0)

    def fuse(self, u, c, j):
        if not self.use_ternary_fusion:
            return u
        w = self.fusion_weights()
        return w[0] * u + w[1] * c + w[2] * j

    def fuse_task(self, logits, u, c, j):
        if not self.use_ternary_fusion:
            return u
        w = torch.softmax(logits, dim=0)
        return w[0] * u + w[1] * c + w[2] * j

    def _ternary_message_u(self, s_u, s_c, h_p, tau):
        gate = self.pos_gate_u(torch.cat([s_u, s_c, h_p], dim=-1))
        base = self.msg_base_u(torch.cat([s_u, s_c, tau], dim=-1))
        return self.msg_refine_u(gate * base)

    def _ternary_message_c(self, s_c, s_u, h_p, tau):
        gate = self.pos_gate_c(torch.cat([s_c, s_u, h_p], dim=-1))
        base = self.msg_base_c(torch.cat([s_c, s_u, tau], dim=-1))
        return self.msg_refine_c(gate * base)

    def _static_graph_inputs(self, users, comps, jobs, durs, gaps, lengths):
        device = users.device
        batch_size, seq_len = comps.shape
        valid = torch.arange(seq_len, device=device).unsqueeze(0) < lengths.to(device).unsqueeze(1)
        user_state = self.user_emb(users)
        comp_state = self.company_lookup(comps)
        job_state = self.job_lookup(jobs)
        time_state = self.encode_time(durs, gaps)
        event_state = self.static_event_project(torch.cat([comp_state, job_state, time_state], dim=-1))
        event_state = event_state * valid.unsqueeze(-1).to(event_state.dtype)
        last_idx = (lengths.to(device) - 1).clamp_min(0)
        last_c = comps[torch.arange(batch_size, device=device), last_idx]
        last_j = jobs[torch.arange(batch_size, device=device), last_idx]
        return user_state, event_state, valid, last_idx, last_c, last_j

    def _encode_static_gcn(self, user_state, event_state, valid):
        mask = valid.unsqueeze(-1).to(event_state.dtype)
        for layer, user_norm, event_norm in zip(
            self.static_gcn_layers,
            self.static_gcn_user_norms,
            self.static_gcn_event_norms,
        ):
            event_sum = (event_state * mask).sum(dim=1)
            degree_u = valid.sum(dim=1, keepdim=True).to(event_state.dtype).clamp_min(1.0) + 1.0
            user_agg = (user_state + event_sum) / degree_u
            event_agg = 0.5 * (event_state + user_state.unsqueeze(1))
            user_next = layer(user_agg)
            event_next = layer(event_agg)
            user_state = user_norm(user_state + self.static_graph_dropout(F.relu(user_next)))
            event_state = event_norm(event_state + self.static_graph_dropout(F.relu(event_next)))
            event_state = event_state * mask
        return user_state, event_state

    def _encode_static_sage(self, user_state, event_state, valid):
        mask = valid.unsqueeze(-1).to(event_state.dtype)
        for user_layer, event_layer, user_norm, event_norm in zip(
            self.static_sage_user_layers,
            self.static_sage_event_layers,
            self.static_sage_user_norms,
            self.static_sage_event_norms,
        ):
            count = valid.sum(dim=1, keepdim=True).to(event_state.dtype).clamp_min(1.0)
            neigh_mean = (event_state * mask).sum(dim=1) / count
            user_next = user_layer(torch.cat([user_state, neigh_mean], dim=-1))
            event_next = event_layer(torch.cat([
                event_state,
                user_state.unsqueeze(1).expand_as(event_state),
            ], dim=-1))
            user_state = user_norm(user_state + self.static_graph_dropout(F.relu(user_next)))
            event_state = event_norm(event_state + self.static_graph_dropout(F.relu(event_next)))
            event_state = event_state * mask
        return user_state, event_state

    def _encode_static_gat(self, user_state, event_state, valid):
        mask = valid.unsqueeze(-1).to(event_state.dtype)
        key_padding_mask = torch.cat([
            torch.zeros(valid.size(0), 1, dtype=torch.bool, device=valid.device),
            ~valid,
        ], dim=1)
        node_state = torch.cat([user_state.unsqueeze(1), event_state], dim=1)
        node_mask = torch.cat([
            torch.ones(valid.size(0), 1, 1, dtype=mask.dtype, device=valid.device),
            mask,
        ], dim=1)
        for attn, ffn, attn_norm, ffn_norm in zip(
            self.static_gat_layers,
            self.static_gat_ffn,
            self.static_gat_attn_norms,
            self.static_gat_ffn_norms,
        ):
            attended, _ = attn(
                node_state,
                node_state,
                node_state,
                key_padding_mask=key_padding_mask,
            )
            node_state = attn_norm(node_state + self.static_graph_dropout(attended))
            node_state = ffn_norm(node_state + ffn(node_state))
            node_state = node_state * node_mask
            node_state[:, 0, :] = node_state[:, 0, :]
        return node_state[:, 0, :], node_state[:, 1:, :]

    def encode_history_static_graph(self, users, comps, jobs, durs, gaps, lengths):
        user_state, event_state, valid, last_idx, last_c, last_j = self._static_graph_inputs(
            users, comps, jobs, durs, gaps, lengths
        )
        if self.graph_backbone == "gcn":
            dyn_u, event_state = self._encode_static_gcn(user_state, event_state, valid)
        elif self.graph_backbone == "sage":
            dyn_u, event_state = self._encode_static_sage(user_state, event_state, valid)
        elif self.graph_backbone == "gat":
            dyn_u, event_state = self._encode_static_gat(user_state, event_state, valid)
        else:
            raise RuntimeError("encode_history_static_graph called for TGN backbone")

        batch_idx = torch.arange(comps.size(0), device=users.device)
        dyn_u = self.static_user_norm(dyn_u)
        last_c_emb = self.static_event_norm(event_state[batch_idx, last_idx])
        last_j_emb = self.job_lookup(last_j)
        graph_c, graph_j = self.temporal_graph_context(users, dyn_u, last_c_emb, last_j_emb, last_c, last_j)
        dyn_u = self.graph_user_norm(dyn_u + torch.sigmoid(self.graph_user_gate) * 0.5 * (graph_c + graph_j))
        last_c_emb = self.graph_comp_norm(last_c_emb + torch.sigmoid(self.graph_comp_gate) * graph_c)
        last_j_emb = self.graph_job_norm(last_j_emb + torch.sigmoid(self.graph_job_gate) * graph_j)
        return dyn_u, last_c_emb, last_j_emb, last_c, last_j

    def encode_history(self, users, comps, jobs, durs, gaps, lengths):
        if self.graph_backbone != "tgn":
            return self.encode_history_static_graph(users, comps, jobs, durs, gaps, lengths)

        device = users.device
        batch_size, seq_len = comps.shape
        u_mem = self.user_emb(users)
        comp_states = []
        job_states = []
        time_embs = self.encode_time(durs, gaps)

        for step in range(seq_len):
            active = (lengths > step).to(device).float().unsqueeze(-1)
            c_mem0 = self.company_lookup(comps[:, step])
            j_emb = self.job_lookup(jobs[:, step])
            tau = time_embs[:, step]

            msg_u = self._ternary_message_u(u_mem, c_mem0, j_emb, tau)
            new_u = self.user_memory_update(msg_u, u_mem)

            msg_c = self._ternary_message_c(c_mem0, u_mem, j_emb, tau)
            c_mem = self.comp_memory_update(msg_c, c_mem0)

            u_mem = active * new_u + (1.0 - active) * u_mem
            c_mem = active * c_mem + (1.0 - active) * c_mem0
            comp_states.append(c_mem)
            job_states.append(active * j_emb)

        comp_events = torch.stack(comp_states, dim=1)
        job_events = torch.stack(job_states, dim=1)
        pad_mask = torch.arange(seq_len, device=device).unsqueeze(0) >= lengths.to(device).unsqueeze(1)
        last_idx = (lengths.to(device) - 1).clamp_min(0)
        event_times = torch.cumsum(gaps.to(device), dim=1)
        last_event_time = event_times.gather(1, last_idx.view(-1, 1))
        rel_times = (last_event_time - event_times).clamp_min(0.0)
        if self.use_temporal_attention:
            if self.use_duration_time:
                rel_time_emb = self.relative_time_project(
                    self.relative_t2v(rel_times.reshape(-1))
                ).view(batch_size, seq_len, -1)
                zero_time_emb = self.relative_time_project(
                    self.relative_t2v(torch.zeros(batch_size, device=device, dtype=gaps.dtype))
                )
            else:
                rel_time_emb = torch.zeros(batch_size, seq_len, self.emb_dim, device=device, dtype=u_mem.dtype)
                zero_time_emb = torch.zeros(batch_size, self.emb_dim, device=device, dtype=u_mem.dtype)
            query = self.temporal_query_project(torch.cat([u_mem, zero_time_emb], dim=-1)).unsqueeze(1)
            temporal_kv = self.temporal_kv_project(torch.cat([comp_events, job_events, rel_time_emb], dim=-1))
            attended, _ = self.temporal_attn(query, temporal_kv, temporal_kv, key_padding_mask=pad_mask)
            dyn_u = self.attn_norm(u_mem + attended.squeeze(1))
        else:
            dyn_u = u_mem

        last_c = comps[torch.arange(batch_size, device=device), last_idx]
        last_j = jobs[torch.arange(batch_size, device=device), last_idx]
        last_c_emb = comp_events[torch.arange(batch_size, device=device), last_idx]
        last_j_emb = self.job_lookup(last_j)
        graph_c, graph_j = self.temporal_graph_context(users, dyn_u, last_c_emb, last_j_emb, last_c, last_j)
        dyn_u = self.graph_user_norm(dyn_u + torch.sigmoid(self.graph_user_gate) * 0.5 * (graph_c + graph_j))
        last_c_emb = self.graph_comp_norm(last_c_emb + torch.sigmoid(self.graph_comp_gate) * graph_c)
        last_j_emb = self.graph_job_norm(last_j_emb + torch.sigmoid(self.graph_job_gate) * graph_j)
        return dyn_u, last_c_emb, last_j_emb, last_c, last_j

    def score_from_states(self, users, dyn_u, last_c_emb, last_j_emb, last_c, last_j,
                          return_user_logits=True, return_aux_logits=False):
        comp_query = self.comp_head(self.fuse_task(self.comp_fusion_logits, dyn_u, last_c_emb, last_j_emb))
        job_query = self.job_head(self.fuse_task(self.job_fusion_logits, dyn_u, last_c_emb, last_j_emb))
        user_query = self.user_head(self.fuse_task(self.user_fusion_logits, dyn_u, last_c_emb, last_j_emb))
        comp_weight = self.company_representations().t()
        job_weight = self.job_representations().t()

        comp_view_w = torch.softmax(self.comp_view_logits, dim=0)
        comp_logits = comp_view_w[0] * (comp_query @ comp_weight)
        comp_logits = comp_logits + comp_view_w[1] * (self.comp_from_user_head(dyn_u) @ comp_weight)
        comp_logits = comp_logits + comp_view_w[2] * (self.comp_from_comp_head(last_c_emb) @ comp_weight)
        comp_logits = comp_logits + comp_view_w[3] * (self.comp_from_job_head(last_j_emb) @ comp_weight)

        job_view_w = torch.softmax(self.job_view_logits, dim=0)
        job_logits = job_view_w[0] * (job_query @ job_weight)
        job_logits = job_logits + job_view_w[1] * (self.job_from_user_head(dyn_u) @ job_weight)
        job_logits = job_logits + job_view_w[2] * (self.job_from_comp_head(last_c_emb) @ job_weight)
        job_logits = job_logits + job_view_w[3] * (self.job_from_job_head(last_j_emb) @ job_weight)

        job_change_logits = None
        if self.use_job_transition:
            state_triplet = torch.cat([dyn_u, last_c_emb, last_j_emb], dim=-1)
            job_change_logits = self.job_change_head(state_triplet).squeeze(-1)
            transition_rows = self.job_transition_delta.index_select(0, last_j)
            if self.job_transition_prior.numel() == self.job_cnt * self.job_cnt:
                transition_rows = transition_rows + F.softplus(self.job_transition_prior_scale) * (
                    self.job_transition_prior.index_select(0, last_j).to(device=job_logits.device, dtype=job_logits.dtype)
                )
            job_logits = job_logits + F.softplus(self.job_transition_logit_scale) * transition_rows
            stay_mask = torch.arange(self.job_cnt, device=job_logits.device).view(1, -1) == last_j.view(-1, 1)
            stay_gate = F.logsigmoid(-job_change_logits).view(-1, 1).to(dtype=job_logits.dtype)
            change_gate = F.logsigmoid(job_change_logits).view(-1, 1).to(dtype=job_logits.dtype)
            job_logits = job_logits + F.softplus(self.job_change_logit_scale) * torch.where(
                stay_mask, stay_gate, change_gate
            )

        stage_logits = None
        if self.stage_cnt > 0 and self.stage_head is not None:
            stage_query = self.stage_head(
                self.fuse_task(self.stage_fusion_logits, dyn_u, last_c_emb, last_j_emb)
            )
            stage_logits = stage_query @ self.stage_emb.weight.t() + self.stage_bias
            if self.job_to_stage.numel() == self.job_cnt and self.stage_job_logit_scale is not None:
                safe_stage = self.job_to_stage.clamp_min(0)
                stage_logp = F.log_softmax(stage_logits.float(), dim=1).to(dtype=job_logits.dtype)
                stage_job_scores = stage_logp.index_select(1, safe_stage)
                valid_stage = (self.job_to_stage >= 0).view(1, -1).to(device=job_logits.device)
                job_logits = job_logits + F.softplus(self.stage_job_logit_scale) * stage_job_scores.masked_fill(
                    ~valid_stage, 0.0
                )

        prior_scale = F.softplus(self.prior_scale)
        comp_logits = comp_logits + self.comp_bias + prior_scale * self.comp_prior
        job_logits = job_logits + self.job_bias + prior_scale * self.job_prior
        comp_logits, job_logits = self.add_structured_priors(comp_logits, job_logits, users, last_c, last_j)
        user_logits = None
        if return_user_logits:
            user_logits = user_query @ self.user_emb.weight.t() + self.user_bias
        if return_aux_logits:
            aux_logits = {}
            if self.field_cnt > 0 and self.field_head is not None:
                field_query = self.field_head(
                    self.fuse_task(self.field_fusion_logits, dyn_u, last_c_emb, last_j_emb)
                )
                aux_logits["field_logits"] = field_query @ self.field_emb.weight.t() + self.field_bias
            if stage_logits is not None:
                aux_logits["stage_logits"] = stage_logits
            if job_change_logits is not None:
                aux_logits["job_change_logits"] = job_change_logits
            return comp_logits, job_logits, user_logits, dyn_u, aux_logits
        return comp_logits, job_logits, user_logits, dyn_u

    def forward(self, users, comps, jobs, durs, gaps, lengths, return_user_logits=True, return_aux_logits=False):
        dyn_u, last_c_emb, last_j_emb, last_c, last_j = self.encode_history(users, comps, jobs, durs, gaps, lengths)
        out = self.score_from_states(
            users, dyn_u, last_c_emb, last_j_emb, last_c, last_j,
            return_user_logits=return_user_logits,
            return_aux_logits=return_aux_logits,
        )
        if return_aux_logits:
            comp_logits, job_logits, user_logits, dyn_u, aux_logits = out
            comp_logits, job_logits = self.add_history_memory_residual(
                comp_logits, job_logits, comps, jobs, lengths
            )
            return comp_logits, job_logits, user_logits, dyn_u, aux_logits
        comp_logits, job_logits, user_logits, dyn_u = out
        comp_logits, job_logits = self.add_history_memory_residual(comp_logits, job_logits, comps, jobs, lengths)
        return comp_logits, job_logits, user_logits, dyn_u

    def forward_from_memory(self, users, user_memory, comp_memory, last_c, last_j,
                            return_user_logits=True, return_aux_logits=False):
        dyn_u = user_memory
        safe_c = last_c.clamp_min(0)
        safe_j = last_j.clamp_min(0)
        last_c_emb = comp_memory.index_select(0, safe_c)
        last_j_emb = self.job_lookup(safe_j)
        missing = (last_c < 0) | (last_j < 0)
        if bool(missing.any()):
            last_c_emb = last_c_emb.masked_fill(missing.unsqueeze(-1), 0.0)
            last_j_emb = last_j_emb.masked_fill(missing.unsqueeze(-1), 0.0)
        graph_c, graph_j = self.temporal_graph_context(users, dyn_u, last_c_emb, last_j_emb, safe_c, safe_j)
        dyn_u = self.graph_user_norm(dyn_u + torch.sigmoid(self.graph_user_gate) * 0.5 * (graph_c + graph_j))
        last_c_emb = self.graph_comp_norm(last_c_emb + torch.sigmoid(self.graph_comp_gate) * graph_c)
        last_j_emb = self.graph_job_norm(last_j_emb + torch.sigmoid(self.graph_job_gate) * graph_j)
        return self.score_from_states(
            users, dyn_u, last_c_emb, last_j_emb, safe_c, safe_j,
            return_user_logits=return_user_logits,
            return_aux_logits=return_aux_logits,
        )

    def triple_contrastive_loss(self, dyn_u, target_c, target_j, users, comp_candidate_mask=None):
        pos_c = self.company_lookup(target_c)
        pos_j = self.job_lookup(target_j)
        fused_pos = self.fuse(dyn_u, pos_c, pos_j)
        pos = self.triple_score(fused_pos).squeeze(-1)

        k = self.triple_neg
        bsz = users.size(0)
        neg_u = torch.randint(self.user_cnt, (bsz, k), device=users.device)
        if comp_candidate_mask is None:
            neg_c = torch.randint(self.comp_cnt, (bsz, k), device=users.device)
        else:
            comp_candidate_mask = comp_candidate_mask.to(device=users.device, dtype=torch.bool)
            valid_ids = torch.nonzero(comp_candidate_mask, as_tuple=False).flatten()
            if valid_ids.numel() > 1:
                pick = torch.randint(valid_ids.numel(), (bsz, k), device=users.device)
                neg_c = valid_ids.index_select(0, pick.reshape(-1)).view(bsz, k)
            else:
                neg_c = torch.randint(self.comp_cnt, (bsz, k), device=users.device)
        neg_j = torch.randint(self.job_cnt, (bsz, k), device=users.device)
        if self.user_cnt > 1:
            neg_u = torch.where(neg_u == users.view(-1, 1), (neg_u + 1) % self.user_cnt, neg_u)
        if self.comp_cnt > 1:
            neg_c = torch.where(neg_c == target_c.view(-1, 1), (neg_c + 1) % self.comp_cnt, neg_c)
        if self.job_cnt > 1:
            neg_j = torch.where(neg_j == target_j.view(-1, 1), (neg_j + 1) % self.job_cnt, neg_j)

        neg_u_emb = self.user_emb(neg_u)
        neg_c_emb = self.company_lookup(neg_c)
        neg_j_emb = self.job_lookup(neg_j)
        pos_c_exp = pos_c.unsqueeze(1).expand(-1, k, -1)
        pos_j_exp = pos_j.unsqueeze(1).expand(-1, k, -1)
        dyn_u_exp = dyn_u.unsqueeze(1).expand(-1, k, -1)

        score_u = self.triple_score(self.fuse(neg_u_emb, pos_c_exp, pos_j_exp)).squeeze(-1)
        score_c = self.triple_score(self.fuse(dyn_u_exp, neg_c_emb, pos_j_exp)).squeeze(-1)
        score_j = self.triple_score(self.fuse(dyn_u_exp, pos_c_exp, neg_j_emb)).squeeze(-1)
        logits = torch.cat([pos.unsqueeze(1), score_u, score_c, score_j], dim=1) / self.contrast_temperature
        labels = torch.zeros(bsz, dtype=torch.long, device=users.device)
        return F.cross_entropy(logits, labels)

    def sampled_margin_loss(self, logits, target, neg_samples=20, margin=0.5, hard_fraction=0.0, candidate_mask=None):
        if neg_samples <= 0 or logits.numel() == 0:
            return logits.new_tensor(0.0)
        bsz, cand_cnt = logits.shape
        if cand_cnt <= 1:
            return logits.new_tensor(0.0)
        if candidate_mask is not None:
            candidate_mask = candidate_mask.to(device=logits.device, dtype=torch.bool)
            if candidate_mask.numel() != cand_cnt or int(candidate_mask.sum().item()) <= 1:
                candidate_mask = None
        hard_count = int(round(neg_samples * max(0.0, min(float(hard_fraction), 1.0))))
        hard_count = min(hard_count, neg_samples)
        neg_parts = []
        if hard_count > 0:
            topk = min(cand_cnt, hard_count + 16)
            hard_logits = logits.detach()
            if candidate_mask is not None:
                hard_logits = hard_logits.masked_fill(~candidate_mask.view(1, -1), torch.finfo(hard_logits.dtype).min)
            hard = torch.topk(hard_logits, k=topk, dim=1).indices
            hard = torch.where(hard == target.view(-1, 1), (hard + 1) % cand_cnt, hard)
            if candidate_mask is not None:
                hard_valid = candidate_mask.index_select(0, hard.reshape(-1)).view_as(hard)
                hard = torch.where(hard_valid, hard, target.view(-1, 1))
            neg_parts.append(hard[:, :hard_count])
        rand_count = neg_samples - hard_count
        if rand_count > 0:
            if candidate_mask is None:
                neg_parts.append(torch.randint(cand_cnt, (bsz, rand_count), device=logits.device))
            else:
                valid_ids = torch.nonzero(candidate_mask, as_tuple=False).flatten()
                pick = torch.randint(valid_ids.numel(), (bsz, rand_count), device=logits.device)
                neg_parts.append(valid_ids.index_select(0, pick.reshape(-1)).view(bsz, rand_count))
        neg = torch.cat(neg_parts, dim=1)
        if cand_cnt > 1:
            neg = torch.where(neg == target.view(-1, 1), (neg + 1) % cand_cnt, neg)
            if candidate_mask is not None:
                neg_valid = candidate_mask.index_select(0, neg.reshape(-1)).view_as(neg)
                fallback = torch.nonzero(candidate_mask, as_tuple=False).flatten()[0]
                neg = torch.where(neg_valid, neg, fallback)
        pos_scores = logits.gather(1, target.view(-1, 1))
        neg_scores = logits.gather(1, neg)
        return torch.clamp(margin - pos_scores + neg_scores, min=0.0).mean()


def weighted_cross_entropy(logits, target, label_weight=None, class_weight=None, label_smoothing=0.0):
    valid = target >= 0
    if not bool(valid.any()):
        return logits.new_tensor(0.0)
    class_weight = class_weight.to(device=logits.device, dtype=torch.float32) if class_weight is not None else None
    per_item = F.cross_entropy(
        logits[valid].float(),
        target[valid],
        weight=class_weight,
        reduction="none",
        label_smoothing=float(label_smoothing or 0.0),
    )
    if label_weight is None:
        return per_item.mean()
    weights = label_weight.to(device=logits.device, dtype=per_item.dtype)[valid].clamp_min(0.05)
    return (per_item * weights).sum() / weights.sum().clamp_min(1e-6)


def multi_positive_nll(logits, positive_ids, label_weight=None, candidate_mask=None):
    if positive_ids.numel() == 0:
        return logits.new_tensor(0.0)
    positive_ids = positive_ids.to(device=logits.device, dtype=torch.long)
    valid = positive_ids >= 0
    has_positive = valid.any(dim=1)
    if not bool(has_positive.any()):
        return logits.new_tensor(0.0)
    safe_ids = positive_ids.clamp_min(0)
    denom_logits = logits
    if candidate_mask is not None:
        candidate_mask = candidate_mask.to(device=logits.device, dtype=torch.bool)
        denom_logits = logits.masked_fill(~candidate_mask.view(1, -1), torch.finfo(logits.dtype).min)
    denom = torch.logsumexp(denom_logits.float(), dim=1)
    pos_logits = denom_logits.gather(1, safe_ids).float()
    pos_logits = pos_logits.masked_fill(~valid, -torch.inf)
    numer = torch.logsumexp(pos_logits, dim=1)
    loss = denom - numer
    loss = loss[has_positive]
    if label_weight is None:
        return loss.mean()
    weights = label_weight.to(device=logits.device, dtype=loss.dtype)[has_positive].clamp_min(0.05)
    return (loss * weights).sum() / weights.sum().clamp_min(1e-6)


def first_positive(positive_ids, fallback=None):
    valid = positive_ids >= 0
    if positive_ids.ndim == 1:
        out = positive_ids.clone()
    else:
        out = positive_ids[:, 0].clone()
        for col in range(1, positive_ids.size(1)):
            out = torch.where((out < 0) & valid[:, col], positive_ids[:, col], out)
    if fallback is not None:
        out = torch.where(out >= 0, out, fallback.to(device=out.device, dtype=out.dtype))
    return out.clamp_min(0)


def filtered_rank(scores, label, filtered_ids=None):
    pos = scores[label]
    higher = int(np.sum(scores > pos))
    if filtered_ids is not None and len(filtered_ids):
        higher -= int(np.sum(scores[filtered_ids] > pos))
    return higher + 1


def _local_company_id(raw_id, user_offset):
    raw_id = int(raw_id)
    return raw_id - user_offset if raw_id >= user_offset else raw_id


def _top_items(counter, limit):
    if limit <= 0 or not counter:
        return []
    return [int(item) for item, _ in counter.most_common(limit)]


def build_candidate_tables(data, global_k=2000, user_k=50, comp_k=300, job_k=500, decay=0.85):
    """Build retrieval tables for large-scale institution reranking evaluation.

    These tables are derived from training histories only. They are intentionally
    separate from the neural scorer: the retrieval stage finds plausible
    institutions, then DAT-TGN reranks that smaller set.
    """
    histories = data["histories"]
    global_top = np.argsort(-data["comp_freq"])[:max(int(global_k), 0)].astype(np.int64).tolist()
    user_comp = defaultdict(Counter)
    comp_to_comp = defaultdict(Counter)
    job_to_comp = defaultdict(Counter)
    max_t = max((t for seq in histories.values() for _, _, t, _, _ in seq), default=data["train_until"])

    for uid, seq in histories.items():
        for c, _, t, _, _ in seq:
            recency = 1.0 + float(decay ** max(max_t - int(t), 0))
            user_comp[int(uid)][int(c)] = max(user_comp[int(uid)].get(int(c), 0.0), recency)
        for (prev_c, prev_j, _, _, _), (next_c, _, _, _, _) in zip(seq[:-1], seq[1:]):
            comp_to_comp[int(prev_c)][int(next_c)] += 1
            job_to_comp[int(prev_j)][int(next_c)] += 1

    return {
        "global_top": global_top,
        "user_comp": {uid: _top_items(counter, int(user_k)) for uid, counter in user_comp.items()},
        "comp_to_comp": {cid: _top_items(counter, int(comp_k)) for cid, counter in comp_to_comp.items()},
        "job_to_comp": {jid: _top_items(counter, int(job_k)) for jid, counter in job_to_comp.items()},
    }


def candidate_rank(scores, label, candidates, filtered_ids=None):
    label = int(label)
    valid = {int(c) for c in candidates if 0 <= int(c) < scores.shape[0]}
    if filtered_ids is not None:
        valid.difference_update(int(c) for c in filtered_ids if 0 <= int(c) < scores.shape[0] and int(c) != label)
    cand_count = len(valid)
    if label not in valid:
        return max(cand_count + 1, 2), cand_count, False
    cand = np.fromiter(valid, dtype=np.int64)
    pos = scores[label]
    return int(np.sum(scores[cand] > pos)) + 1, cand_count, True


def metric_summary(ranks):
    if not ranks:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    return (
        float(np.mean([1.0 / r for r in ranks])),
        float(np.mean([r <= 1 for r in ranks]) * 100.0),
        float(np.mean([r <= 3 for r in ranks]) * 100.0),
        float(np.mean([r <= 5 for r in ranks]) * 100.0),
        float(np.mean([r <= 10 for r in ranks]) * 100.0),
    )


def init_stream_memory(model, data, device, init="embedding"):
    active_users = sorted(int(uid) for uid in data["histories"].keys())
    user_row = {uid: row for row, uid in enumerate(active_users)}
    active_tensor = torch.as_tensor(active_users, dtype=torch.long, device=device)
    if str(init).lower() == "zero":
        user_memory = torch.zeros(len(active_users), model.emb_dim, device=device)
        comp_memory = torch.zeros(data["comp_cnt"], model.emb_dim, device=device)
    else:
        user_memory = model.user_emb(active_tensor).detach().clone()
        comp_memory = model.company_representations().detach().clone()
    return {
        "active_users": active_users,
        "active_user_tensor": active_tensor,
        "user_row": user_row,
        "user_memory": user_memory,
        "comp_memory": comp_memory,
        "last_comp": torch.full((len(active_users),), -1, dtype=torch.long, device=device),
        "last_job": torch.full((len(active_users),), -1, dtype=torch.long, device=device),
    }


def detach_stream_memory(state):
    state["user_memory"] = state["user_memory"].detach()
    state["comp_memory"] = state["comp_memory"].detach()


def build_stream_events(data, state):
    events = []
    for uid, seq in data["histories"].items():
        row = state["user_row"].get(int(uid))
        if row is None:
            continue
        fields = data.get("field_histories", {}).get(uid)
        stages = data.get("stage_histories", {}).get(uid)
        weights = data.get("label_weight_histories", {}).get(uid)
        if fields is None or len(fields) != len(seq):
            fields = [-1] * len(seq)
        if stages is None or len(stages) != len(seq):
            stages = [-1] * len(seq)
        if weights is None or len(weights) != len(seq):
            weights = [1.0] * len(seq)
        for idx, (c, j, t, dur, gap) in enumerate(seq):
            events.append({
                "time": int(t),
                "uid": int(uid),
                "row": int(row),
                "comp": int(c),
                "job": int(j),
                "dur": int(dur),
                "gap": int(gap),
                "field": int(fields[idx]),
                "stage": int(stages[idx]),
                "weight": float(weights[idx]),
            })
    events.sort(key=lambda x: (x["time"], x["uid"], x["comp"], x["job"]))
    return events


def stream_update_batch(model, state, events, device):
    if not events:
        return
    user_rows = torch.as_tensor([e["row"] for e in events], dtype=torch.long, device=device)
    comp_ids = torch.as_tensor([e["comp"] for e in events], dtype=torch.long, device=device)
    job_ids = torch.as_tensor([e["job"] for e in events], dtype=torch.long, device=device)
    durs = torch.as_tensor([e["dur"] for e in events], dtype=torch.float32, device=device)
    gaps = torch.as_tensor([e["gap"] for e in events], dtype=torch.float32, device=device)

    u_mem = state["user_memory"].index_select(0, user_rows)
    c_mem0 = state["comp_memory"].index_select(0, comp_ids)
    j_emb = model.job_lookup(job_ids)
    tau = model.time_project(torch.cat([model.dur_t2v(durs), model.gap_t2v(gaps)], dim=-1))

    msg_u = model._ternary_message_u(u_mem, c_mem0, j_emb, tau)
    msg_c = model._ternary_message_c(c_mem0, u_mem, j_emb, tau)

    unique_u, inv_u = torch.unique(user_rows, sorted=True, return_inverse=True)
    agg_u = torch.zeros(unique_u.size(0), model.emb_dim, device=device, dtype=msg_u.dtype)
    cnt_u = torch.zeros(unique_u.size(0), 1, device=device, dtype=msg_u.dtype)
    agg_u.index_add_(0, inv_u, msg_u)
    cnt_u.index_add_(0, inv_u, torch.ones(msg_u.size(0), 1, device=device, dtype=msg_u.dtype))
    prev_u = state["user_memory"].index_select(0, unique_u)
    upd_u = model.user_memory_update(agg_u / cnt_u.clamp_min(1.0), prev_u)
    state["user_memory"] = state["user_memory"].index_copy(0, unique_u, upd_u)

    unique_c, inv_c = torch.unique(comp_ids, sorted=True, return_inverse=True)
    agg_c = torch.zeros(unique_c.size(0), model.emb_dim, device=device, dtype=msg_c.dtype)
    cnt_c = torch.zeros(unique_c.size(0), 1, device=device, dtype=msg_c.dtype)
    agg_c.index_add_(0, inv_c, msg_c)
    cnt_c.index_add_(0, inv_c, torch.ones(msg_c.size(0), 1, device=device, dtype=msg_c.dtype))
    prev_c = state["comp_memory"].index_select(0, unique_c)
    upd_c = model.comp_memory_update(agg_c / cnt_c.clamp_min(1.0), prev_c)
    state["comp_memory"] = state["comp_memory"].index_copy(0, unique_c, upd_c)

    last_by_user = {}
    for event in events:
        last_by_user[int(event["row"])] = (int(event["comp"]), int(event["job"]))
    last_rows = torch.as_tensor(list(last_by_user.keys()), dtype=torch.long, device=device)
    last_comp = torch.as_tensor([v[0] for v in last_by_user.values()], dtype=torch.long, device=device)
    last_job = torch.as_tensor([v[1] for v in last_by_user.values()], dtype=torch.long, device=device)
    state["last_comp"].index_copy_(0, last_rows, last_comp)
    state["last_job"].index_copy_(0, last_rows, last_job)


def update_stream_until(model, state, events, start_idx, cutoff_time, device):
    idx = start_idx
    while idx < len(events) and int(events[idx]["time"]) <= cutoff_time:
        event_time = int(events[idx]["time"])
        end = idx + 1
        while end < len(events) and int(events[end]["time"]) == event_time:
            end += 1
        with torch.no_grad():
            stream_update_batch(model, state, events[idx:end], device)
            detach_stream_memory(state)
        idx = end
    return idx


def build_stream_target_groups(data, state, horizon=1, multi_label=True):
    horizon = max(int(horizon), 1)
    grouped = defaultdict(lambda: defaultdict(lambda: {
        "comps": set(), "jobs": set(), "fields": set(), "stages": set(), "weights": [],
    }))
    for event in build_stream_events(data, state):
        grouped[int(event["time"])][int(event["uid"])]["comps"].add(int(event["comp"]))
        grouped[int(event["time"])][int(event["uid"])]["jobs"].add(int(event["job"]))
        if int(event["field"]) >= 0:
            grouped[int(event["time"])][int(event["uid"])]["fields"].add(int(event["field"]))
        if int(event["stage"]) >= 0:
            grouped[int(event["time"])][int(event["uid"])]["stages"].add(int(event["stage"]))
        grouped[int(event["time"])][int(event["uid"])]["weights"].append(float(event["weight"]))

    out = []
    for target_time in sorted(grouped):
        if target_time - horizon < 0:
            continue
        for uid, vals in grouped[target_time].items():
            row = state["user_row"].get(int(uid))
            if row is None:
                continue
            out.append({
                "time": int(target_time),
                "uid": int(uid),
                "row": int(row),
                "comps": sorted(vals["comps"]),
                "jobs": sorted(vals["jobs"]),
                "fields": sorted(vals["fields"]),
                "stages": sorted(vals["stages"]),
                "weight": float(np.mean(vals["weights"])) if vals["weights"] else 1.0,
            })
    out.sort(key=lambda x: (x["time"], x["uid"]))
    return out


def _pad_targets_from_records(records, key, device):
    values = [r[key] for r in records]
    max_count = max((len(v) for v in values), default=0)
    max_count = max(max_count, 1)
    out = torch.full((len(records), max_count), -1, dtype=torch.long, device=device)
    for row, ids in enumerate(values):
        if ids:
            out[row, :len(ids)] = torch.as_tensor(ids, dtype=torch.long, device=device)
    return out


def train_global_stream_epoch(
    model, data, device, optimizer, scaler, horizon, batch_size,
    use_amp, amp_dtype, comp_candidate_mask=None, use_field_aux=False,
    use_stage_aux=False, comp_weight=1.0, job_weight=1.0, user_weight=0.0,
    triple_weight=0.0, field_aux_weight=0.0, stage_aux_weight=0.0,
    use_job_transition=False, job_change_weight=0.0,
    comp_margin_weight=0.0, job_margin_weight=0.0, margin_neg=0,
    margin=0.5, hard_neg_fraction=0.0, job_class_weight=None,
    job_label_smoothing=0.0, memory_init="embedding",
):
    model.train()
    state = init_stream_memory(model, data, device, init=memory_init)
    events = build_stream_events(data, state)
    targets = build_stream_target_groups(data, state, horizon=horizon, multi_label=True)
    by_time = defaultdict(list)
    for item in targets:
        by_time[int(item["time"])].append(item)

    event_idx = 0
    total_loss = 0.0
    total_batches = 0
    for target_time in sorted(by_time):
        event_idx = update_stream_until(model, state, events, event_idx, int(target_time) - max(int(horizon), 1), device)
        records = by_time[target_time]
        for start in range(0, len(records), batch_size):
            chunk = records[start:start + batch_size]
            user_rows = torch.as_tensor([r["row"] for r in chunk], dtype=torch.long, device=device)
            ready = state["last_job"].index_select(0, user_rows) >= 0
            if not bool(ready.any()):
                continue
            chunk = [r for keep, r in zip(ready.detach().cpu().tolist(), chunk) if keep]
            user_rows = torch.as_tensor([r["row"] for r in chunk], dtype=torch.long, device=device)
            users = torch.as_tensor([r["uid"] for r in chunk], dtype=torch.long, device=device)
            label_weight = torch.as_tensor([r["weight"] for r in chunk], dtype=torch.float32, device=device)
            target_cs = _pad_targets_from_records(chunk, "comps", device)
            target_js = _pad_targets_from_records(chunk, "jobs", device)
            target_fields = _pad_targets_from_records(chunk, "fields", device)
            target_stages = _pad_targets_from_records(chunk, "stages", device)
            target_c = first_positive(target_cs)
            target_j = first_positive(target_js)

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp, dtype=amp_dtype):
                out = model.forward_from_memory(
                    users,
                    state["user_memory"].index_select(0, user_rows),
                    state["comp_memory"],
                    state["last_comp"].index_select(0, user_rows),
                    state["last_job"].index_select(0, user_rows),
                    return_user_logits=user_weight > 0,
                    return_aux_logits=use_field_aux or use_stage_aux or use_job_transition,
                )
                if use_field_aux or use_stage_aux or use_job_transition:
                    comp_logits, job_logits, user_logits, dyn_u, aux_logits = out
                else:
                    comp_logits, job_logits, user_logits, dyn_u = out
                    aux_logits = {}
                comp_loss = multi_positive_nll(comp_logits, target_cs, label_weight, candidate_mask=comp_candidate_mask)
                job_loss = multi_positive_nll(job_logits, target_js, label_weight)
                if use_field_aux and "field_logits" in aux_logits:
                    field_loss = multi_positive_nll(aux_logits["field_logits"], target_fields, label_weight)
                else:
                    field_loss = comp_logits.new_tensor(0.0)
                if use_stage_aux and "stage_logits" in aux_logits:
                    stage_loss = multi_positive_nll(aux_logits["stage_logits"], target_stages, label_weight)
                else:
                    stage_loss = comp_logits.new_tensor(0.0)
                if use_job_transition and "job_change_logits" in aux_logits:
                    last_j = state["last_job"].index_select(0, user_rows)
                    valid_targets = target_js >= 0
                    changed_target = ((target_js != last_j.view(-1, 1)) & valid_targets).any(dim=1).float()
                    job_change_loss = F.binary_cross_entropy_with_logits(
                        aux_logits["job_change_logits"].float(),
                        changed_target,
                    )
                else:
                    job_change_loss = comp_logits.new_tensor(0.0)
                user_loss = F.cross_entropy(user_logits, users) if user_weight > 0 and user_logits is not None else comp_logits.new_tensor(0.0)
                triple_loss = model.triple_contrastive_loss(
                    dyn_u, target_c, target_j, users, comp_candidate_mask=comp_candidate_mask
                ) if triple_weight > 0 else comp_logits.new_tensor(0.0)
                comp_margin_loss = model.sampled_margin_loss(
                    comp_logits, target_c, neg_samples=margin_neg, margin=margin,
                    hard_fraction=hard_neg_fraction, candidate_mask=comp_candidate_mask,
                ) if comp_margin_weight > 0 else comp_logits.new_tensor(0.0)
                job_margin_loss = model.sampled_margin_loss(
                    job_logits, target_j, neg_samples=margin_neg, margin=margin,
                    hard_fraction=hard_neg_fraction,
                ) if job_margin_weight > 0 else comp_logits.new_tensor(0.0)
                loss = (
                    comp_weight * comp_loss
                    + job_weight * job_loss
                    + user_weight * user_loss
                    + triple_weight * triple_loss
                    + comp_margin_weight * comp_margin_loss
                    + job_margin_weight * job_margin_loss
                    + field_aux_weight * field_loss
                    + stage_aux_weight * stage_loss
                    + job_change_weight * job_change_loss
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach().cpu())
            total_batches += 1
        detach_stream_memory(state)
    return total_loss / max(total_batches, 1), len(targets)


def evaluate_global_stream(model, data, device, horizon=1, eval_batch_size=512, memory_init="embedding"):
    model.eval()
    use_amp = device.type == "cuda" and os.environ.get("DAT_TGN_AMP", "1") != "0"
    amp_dtype_name = os.environ.get("DAT_TGN_AMP_DTYPE", "float16").strip().lower()
    amp_dtype = torch.bfloat16 if amp_dtype_name in {"bf16", "bfloat16"} else torch.float16
    state = init_stream_memory(model, data, device, init=memory_init)
    events = build_stream_events(data, state)
    update_stream_until(model, state, events, 0, data["train_until"], device)

    eval_time = data["train_until"] + horizon
    user_offset = data["user_id_offset"]
    comp_ranks, job_ranks = [], []
    job_changed_ranks, job_unchanged_ranks = [], []
    field_ranks, stage_ranks = [], []
    comp_seen_ranks, comp_unseen_ranks = [], []
    train_seen_companies = {int(c) for seq in data["histories"].values() for c, _, _, _, _ in seq}
    field_eval_enabled = int(getattr(model, "field_cnt", 0) or 0) > 0 and bool(data.get("future_fields"))
    stage_eval_enabled = int(getattr(model, "stage_cnt", 0) or 0) > 0 and bool(data.get("future_stages"))

    eval_items = []
    for uid in data["test_users"]:
        row = state["user_row"].get(int(uid))
        if row is None or int(state["last_job"][row].detach().cpu()) < 0:
            continue
        labels_c = data["future_companies"].get(uid, {}).get(eval_time, set())
        labels_j = data["future_jobs"].get(uid, {}).get(eval_time, set())
        labels_f = data.get("future_fields", {}).get(uid, {}).get(eval_time, set()) if field_eval_enabled else set()
        labels_s = data.get("future_stages", {}).get(uid, {}).get(eval_time, set()) if stage_eval_enabled else set()
        if not labels_c and not labels_j and not labels_f and not labels_s:
            continue
        past = np.array(sorted({c for c, _, _, _, _ in data["histories"][uid]}), dtype=np.int64)
        eval_items.append((uid, row, labels_c, labels_j, labels_f, labels_s, past))

    with torch.no_grad():
        for start in range(0, len(eval_items), eval_batch_size):
            chunk = eval_items[start:start + eval_batch_size]
            users = torch.as_tensor([x[0] for x in chunk], dtype=torch.long, device=device)
            user_rows = torch.as_tensor([x[1] for x in chunk], dtype=torch.long, device=device)
            with torch.cuda.amp.autocast(enabled=use_amp, dtype=amp_dtype):
                out = model.forward_from_memory(
                    users,
                    state["user_memory"].index_select(0, user_rows),
                    state["comp_memory"],
                    state["last_comp"].index_select(0, user_rows),
                    state["last_job"].index_select(0, user_rows),
                    return_user_logits=False,
                    return_aux_logits=field_eval_enabled or stage_eval_enabled,
                )
            if field_eval_enabled or stage_eval_enabled:
                comp_logits, job_logits, _, _, aux_logits = out
                field_scores_batch = aux_logits.get("field_logits")
                stage_scores_batch = aux_logits.get("stage_logits")
                field_scores_batch = field_scores_batch.cpu().numpy() if field_scores_batch is not None else None
                stage_scores_batch = stage_scores_batch.cpu().numpy() if stage_scores_batch is not None else None
            else:
                comp_logits, job_logits, _, _ = out
                field_scores_batch = stage_scores_batch = None
            comp_scores_batch = comp_logits.cpu().numpy()
            job_scores_batch = job_logits.cpu().numpy()
            last_jobs = state["last_job"].index_select(0, user_rows).detach().cpu().numpy()

            for row_idx, (uid, _, labels_c_global, labels_j, labels_f, labels_s, past) in enumerate(chunk):
                comp_scores = comp_scores_batch[row_idx]
                job_scores = job_scores_batch[row_idx]
                for c_global in labels_c_global:
                    c = _local_company_id(c_global, user_offset)
                    if 0 <= c < data["comp_cnt"]:
                        other_pos = [
                            _local_company_id(other, user_offset)
                            for other in labels_c_global
                            if int(other) != int(c_global)
                        ]
                        filtered = np.array(
                            sorted({int(x) for x in list(past) + other_pos if 0 <= int(x) < data["comp_cnt"]}),
                            dtype=np.int64,
                        )
                        rank = filtered_rank(comp_scores, c, filtered)
                        comp_ranks.append(rank)
                        if c in train_seen_companies:
                            comp_seen_ranks.append(rank)
                        else:
                            comp_unseen_ranks.append(rank)
                for j in labels_j:
                    j = int(j)
                    if 0 <= j < data["job_cnt"]:
                        rank = filtered_rank(job_scores, j, [int(other) for other in labels_j if int(other) != j])
                        job_ranks.append(rank)
                        if j == int(last_jobs[row_idx]):
                            job_unchanged_ranks.append(rank)
                        else:
                            job_changed_ranks.append(rank)
                if field_scores_batch is not None:
                    field_scores = field_scores_batch[row_idx]
                    for field_id in labels_f:
                        field_id = int(field_id)
                        if 0 <= field_id < field_scores.shape[0]:
                            field_ranks.append(filtered_rank(
                                field_scores, field_id, [int(other) for other in labels_f if int(other) != field_id]
                            ))
                if stage_scores_batch is not None:
                    stage_scores = stage_scores_batch[row_idx]
                    for stage_id in labels_s:
                        stage_id = int(stage_id)
                        if 0 <= stage_id < stage_scores.shape[0]:
                            stage_ranks.append(filtered_rank(
                                stage_scores, stage_id, [int(other) for other in labels_s if int(other) != stage_id]
                            ))

    keys = ["mrr", "hits1", "hits3", "hits5", "hits10"]
    cm = metric_summary(comp_ranks)
    jm = metric_summary(job_ranks)
    avg = tuple((a + b) / 2.0 for a, b in zip(cm, jm))
    result = {
        "company_labels": len(comp_ranks),
        "company_seen_labels": len(comp_seen_ranks),
        "company_unseen_labels": len(comp_unseen_ranks),
        "job_labels": len(job_ranks),
        "job_changed_labels": len(job_changed_ranks),
        "job_unchanged_labels": len(job_unchanged_ranks),
        "field_labels": len(field_ranks),
        "stage_labels": len(stage_ranks),
        "global_memory_eval": True,
    }
    for prefix, vals in [("company", cm), ("job", jm), ("avg", avg)]:
        for k, v in zip(keys, vals):
            result[f"{prefix}_{k}"] = round(v, 6)
    for prefix, ranks in [("job_changed", job_changed_ranks), ("job_unchanged", job_unchanged_ranks)]:
        vals = metric_summary(ranks)
        for k, v in zip(keys, vals):
            result[f"{prefix}_{k}"] = round(v, 6)
    for prefix, ranks in [("field", field_ranks), ("stage", stage_ranks), ("company_seen", comp_seen_ranks), ("company_unseen", comp_unseen_ranks)]:
        vals = metric_summary(ranks)
        for k, v in zip(keys, vals):
            result[f"{prefix}_{k}"] = round(v, 6)
    company_mrr = result.get("company_mrr", 0.0)
    job_mrr = result.get("job_mrr", 0.0)
    changed_mrr = result.get("job_changed_mrr", 0.0)
    result["balanced_mrr"] = round(2.0 * company_mrr * job_mrr / max(company_mrr + job_mrr, 1e-12), 6)
    result["balanced_changed_mrr"] = round(
        2.0 * company_mrr * changed_mrr / max(company_mrr + changed_mrr, 1e-12), 6
    )
    return result


def evaluate(model, data, device, max_len, horizon=1, eval_batch_size=512,
             candidate_config=None, candidate_tables=None):
    model.eval()
    candidate_config = candidate_config or {}
    candidate_enabled = bool(candidate_config.get("enabled", False))
    if candidate_enabled and candidate_tables is None:
        candidate_tables = build_candidate_tables(
            data,
            candidate_config.get("global_k", 2000),
            candidate_config.get("user_k", 50),
            candidate_config.get("comp_k", 300),
            candidate_config.get("job_k", 500),
            candidate_config.get("prior_decay", 0.85),
        )
    use_amp = device.type == "cuda" and os.environ.get("DAT_TGN_AMP", "1") != "0"
    amp_dtype_name = os.environ.get("DAT_TGN_AMP_DTYPE", "float16").strip().lower()
    amp_dtype = torch.bfloat16 if amp_dtype_name in {"bf16", "bfloat16"} else torch.float16
    eval_time = data["train_until"] + horizon
    comp_ranks, job_ranks = [], []
    job_changed_ranks, job_unchanged_ranks = [], []
    field_ranks = []
    stage_ranks = []
    comp_seen_ranks, comp_unseen_ranks = [], []
    candidate_comp_ranks, candidate_seen_ranks, candidate_unseen_ranks = [], [], []
    candidate_sizes, candidate_hits = [], []
    candidate_seen_hits, candidate_unseen_hits = [], []
    user_offset = data["user_id_offset"]
    eval_items = []
    field_eval_enabled = (
        int(getattr(model, "field_cnt", 0) or 0) > 0
        and bool(data.get("future_fields"))
    )
    stage_eval_enabled = (
        int(getattr(model, "stage_cnt", 0) or 0) > 0
        and bool(data.get("future_stages"))
    )
    train_seen_companies = {
        int(c)
        for seq in data["histories"].values()
        for c, _, _, _, _ in seq
    }

    for uid in data["test_users"]:
        labels_c_global = data["future_companies"].get(uid, {}).get(eval_time, set())
        labels_j = data["future_jobs"].get(uid, {}).get(eval_time, set())
        labels_f = data.get("future_fields", {}).get(uid, {}).get(eval_time, set()) if field_eval_enabled else set()
        labels_s = data.get("future_stages", {}).get(uid, {}).get(eval_time, set()) if stage_eval_enabled else set()
        if not labels_c_global and not labels_j and not labels_f and not labels_s:
            continue
        prefix = data["histories"][uid][-max_len:]
        past = np.array(sorted({c for c, _, _, _, _ in data["histories"][uid]}), dtype=np.int64)
        last_c, last_j = data["histories"][uid][-1][0], data["histories"][uid][-1][1]
        eval_items.append((uid, prefix, labels_c_global, labels_j, labels_f, labels_s, past, last_c, last_j))

    with torch.no_grad():
        for start in range(0, len(eval_items), eval_batch_size):
            chunk = eval_items[start:start + eval_batch_size]
            users, comps, jobs, durs, gaps, lengths, _, _ = collate_events(
                [(uid, prefix, 0, 0) for uid, prefix, _, _, _, _, _, _, _ in chunk]
            )
            users = users.to(device)
            comps = comps.to(device)
            jobs = jobs.to(device)
            durs = durs.to(device)
            gaps = gaps.to(device)
            lengths = lengths.to(device)
            with torch.cuda.amp.autocast(enabled=use_amp, dtype=amp_dtype):
                if field_eval_enabled or stage_eval_enabled:
                    comp_logits, job_logits, _, _, aux_logits = model(
                        users, comps, jobs, durs, gaps, lengths,
                        return_user_logits=False,
                        return_aux_logits=True,
                    )
                    field_scores_batch = (
                        aux_logits["field_logits"].cpu().numpy()
                        if "field_logits" in aux_logits else None
                    )
                    stage_scores_batch = (
                        aux_logits["stage_logits"].cpu().numpy()
                        if "stage_logits" in aux_logits else None
                    )
                else:
                    comp_logits, job_logits, _, _ = model(
                        users, comps, jobs, durs, gaps, lengths, return_user_logits=False
                    )
                    field_scores_batch = None
                    stage_scores_batch = None
            comp_scores_batch = comp_logits.cpu().numpy()
            job_scores_batch = job_logits.cpu().numpy()

            for row, (uid, _, labels_c_global, labels_j, labels_f, labels_s, past, last_c, last_j) in enumerate(chunk):
                comp_scores = comp_scores_batch[row]
                job_scores = job_scores_batch[row]
                field_scores = field_scores_batch[row] if field_scores_batch is not None else None
                stage_scores = stage_scores_batch[row] if stage_scores_batch is not None else None
                candidates = None
                if candidate_enabled:
                    candidates = []
                    candidates.extend(candidate_tables.get("global_top", []))
                    candidates.extend(candidate_tables.get("user_comp", {}).get(int(uid), []))
                    candidates.extend(candidate_tables.get("comp_to_comp", {}).get(int(last_c), []))
                    candidates.extend(candidate_tables.get("job_to_comp", {}).get(int(last_j), []))
                    pred_job_k = int(candidate_config.get("pred_job_k", 5))
                    if pred_job_k > 0 and job_scores.size:
                        k = min(pred_job_k, job_scores.size)
                        pred_jobs = np.argpartition(-job_scores, k - 1)[:k]
                        for pred_j in pred_jobs:
                            candidates.extend(candidate_tables.get("job_to_comp", {}).get(int(pred_j), []))
                    model_top_k = int(candidate_config.get("model_top_k", 0))
                    if model_top_k > 0 and comp_scores.size:
                        k = min(model_top_k, comp_scores.size)
                        if k >= comp_scores.size:
                            model_top = np.arange(comp_scores.size, dtype=np.int64)
                        else:
                            model_top = np.argpartition(-comp_scores, k - 1)[:k]
                        candidates.extend(int(c) for c in model_top)
                    max_candidates = int(candidate_config.get("max_candidates", 5000))
                    if max_candidates > 0:
                        unique = np.fromiter(
                            {int(c) for c in candidates if 0 <= int(c) < data["comp_cnt"]},
                            dtype=np.int64,
                        )
                        if unique.size > max_candidates:
                            top = np.argpartition(-comp_scores[unique], max_candidates - 1)[:max_candidates]
                            candidates = unique[top].tolist()
                        else:
                            candidates = unique.tolist()
                for c_global in labels_c_global:
                    c = _local_company_id(c_global, user_offset)
                    if 0 <= c < data["comp_cnt"]:
                        other_pos = [
                            _local_company_id(other, user_offset)
                            for other in labels_c_global
                            if int(other) != int(c_global)
                        ]
                        filtered = np.array(
                            sorted({int(x) for x in list(past) + other_pos if 0 <= int(x) < data["comp_cnt"]}),
                            dtype=np.int64,
                        )
                        full_rank = filtered_rank(comp_scores, c, filtered)
                        comp_ranks.append(full_rank)
                        if c in train_seen_companies:
                            comp_seen_ranks.append(full_rank)
                        else:
                            comp_unseen_ranks.append(full_rank)
                        if candidate_enabled:
                            rank, cand_count, found = candidate_rank(comp_scores, c, candidates, past)
                            candidate_sizes.append(cand_count)
                            candidate_hits.append(found)
                            candidate_comp_ranks.append(rank)
                            if c in train_seen_companies:
                                candidate_seen_ranks.append(rank)
                                candidate_seen_hits.append(found)
                            else:
                                candidate_unseen_ranks.append(rank)
                                candidate_unseen_hits.append(found)
                for j in labels_j:
                    j = int(j)
                    if 0 <= j < data["job_cnt"]:
                        other_jobs = [int(other) for other in labels_j if int(other) != j]
                        rank = filtered_rank(job_scores, j, other_jobs)
                        job_ranks.append(rank)
                        if j == int(last_j):
                            job_unchanged_ranks.append(rank)
                        else:
                            job_changed_ranks.append(rank)
                if field_scores is not None:
                    for field_id in labels_f:
                        field_id = int(field_id)
                        if 0 <= field_id < field_scores.shape[0]:
                            other_fields = [int(other) for other in labels_f if int(other) != field_id]
                            field_ranks.append(filtered_rank(field_scores, field_id, other_fields))
                if stage_scores is not None:
                    for stage_id in labels_s:
                        stage_id = int(stage_id)
                        if 0 <= stage_id < stage_scores.shape[0]:
                            other_stages = [int(other) for other in labels_s if int(other) != stage_id]
                            stage_ranks.append(filtered_rank(stage_scores, stage_id, other_stages))

    cm = metric_summary(comp_ranks)
    jm = metric_summary(job_ranks)
    avg = tuple((a + b) / 2.0 for a, b in zip(cm, jm))
    keys = ["mrr", "hits1", "hits3", "hits5", "hits10"]
    result = {
        "company_labels": len(comp_ranks),
        "company_seen_labels": len(comp_seen_ranks),
        "company_unseen_labels": len(comp_unseen_ranks),
        "job_labels": len(job_ranks),
        "job_changed_labels": len(job_changed_ranks),
        "job_unchanged_labels": len(job_unchanged_ranks),
        "field_labels": len(field_ranks),
        "stage_labels": len(stage_ranks),
        "candidate_eval_enabled": bool(candidate_enabled),
        "company_candidate_recall": round(float(np.mean(candidate_hits)) * 100.0, 6) if candidate_hits else 0.0,
        "company_seen_candidate_recall": round(float(np.mean(candidate_seen_hits)) * 100.0, 6) if candidate_seen_hits else 0.0,
        "company_unseen_candidate_recall": round(float(np.mean(candidate_unseen_hits)) * 100.0, 6) if candidate_unseen_hits else 0.0,
        "avg_candidate_count": round(float(np.mean(candidate_sizes)), 2) if candidate_sizes else 0.0,
        "median_candidate_count": round(float(np.median(candidate_sizes)), 2) if candidate_sizes else 0.0,
    }
    for prefix, vals in [("company", cm), ("job", jm), ("avg", avg)]:
        for k, v in zip(keys, vals):
            result[f"{prefix}_{k}"] = round(v, 6)
    for prefix, ranks in [
        ("job_changed", job_changed_ranks),
        ("job_unchanged", job_unchanged_ranks),
    ]:
        vals = metric_summary(ranks)
        for k, v in zip(keys, vals):
            result[f"{prefix}_{k}"] = round(v, 6)
    company_mrr = result.get("company_mrr", 0.0)
    job_mrr = result.get("job_mrr", 0.0)
    changed_mrr = result.get("job_changed_mrr", 0.0)
    result["balanced_mrr"] = round(
        2.0 * company_mrr * job_mrr / max(company_mrr + job_mrr, 1e-12),
        6,
    )
    result["balanced_changed_mrr"] = round(
        2.0 * company_mrr * changed_mrr / max(company_mrr + changed_mrr, 1e-12),
        6,
    )
    fm = metric_summary(field_ranks)
    for k, v in zip(keys, fm):
        result[f"field_{k}"] = round(v, 6)
    sm = metric_summary(stage_ranks)
    for k, v in zip(keys, sm):
        result[f"stage_{k}"] = round(v, 6)
    for prefix, ranks in [("company_seen", comp_seen_ranks), ("company_unseen", comp_unseen_ranks)]:
        vals = metric_summary(ranks)
        for k, v in zip(keys, vals):
            result[f"{prefix}_{k}"] = round(v, 6)
    if candidate_enabled:
        ccm = metric_summary(candidate_comp_ranks)
        cavg = tuple((a + b) / 2.0 for a, b in zip(ccm, jm))
        for prefix, vals in [("candidate_company", ccm), ("candidate_avg", cavg)]:
            for k, v in zip(keys, vals):
                result[f"{prefix}_{k}"] = round(v, 6)
        for prefix, ranks in [
            ("candidate_company_seen", candidate_seen_ranks),
            ("candidate_company_unseen", candidate_unseen_ranks),
        ]:
            vals = metric_summary(ranks)
            for k, v in zip(keys, vals):
                result[f"{prefix}_{k}"] = round(v, 6)
    return result


def main():
    parser = argparse.ArgumentParser()
    root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    parser.add_argument("--data-dir", default=os.path.join(root, "dataset", "long_term"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--emb-dim", type=int, default=256)
    parser.add_argument("--max-len", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--triple-weight", type=float, default=0.1)
    parser.add_argument("--triple-neg", type=int, default=5)
    parser.add_argument("--contrast-tau", type=float, default=0.2)
    parser.add_argument("--attention-heads", type=int, default=4)
    parser.add_argument("--user-weight", type=float, default=0.05)
    parser.add_argument("--comp-weight", type=float, default=3.0)
    parser.add_argument("--job-weight", type=float, default=1.0)
    parser.add_argument("--field-aux-weight", type=float, default=0.0)
    parser.add_argument("--comp-margin-weight", type=float, default=1.0)
    parser.add_argument("--job-margin-weight", type=float, default=0.1)
    parser.add_argument("--margin-neg", type=int, default=80)
    parser.add_argument("--margin", type=float, default=0.5)
    parser.add_argument("--hard-neg-fraction", type=float, default=0.75)
    parser.add_argument("--prior-topk", type=int, default=64)
    parser.add_argument("--user-prior-topk", type=int, default=16)
    parser.add_argument("--prior-decay", type=float, default=0.85)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--horizon-aware-train", action="store_true")
    parser.add_argument("--train-until", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=1024)
    parser.add_argument("--out-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "dat_tgn_master_results"))
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--expand-duration", dest="expand_duration", action="store_true", default=True)
    parser.add_argument("--no-expand-duration", dest="expand_duration", action="store_false")
    parser.add_argument("--use-duration-time", dest="use_duration_time", action="store_true", default=True)
    parser.add_argument("--no-duration-time", dest="use_duration_time", action="store_false")
    parser.add_argument("--use-temporal-attention", dest="use_temporal_attention", action="store_true", default=True)
    parser.add_argument("--no-temporal-attention", dest="use_temporal_attention", action="store_false")
    parser.add_argument("--use-ternary-fusion", dest="use_ternary_fusion", action="store_true", default=True)
    parser.add_argument("--no-ternary-fusion", dest="use_ternary_fusion", action="store_false")
    parser.add_argument("--graph-backbone", default="tgn", choices=["tgn", "gcn", "sage", "graphsage", "gat"])
    parser.add_argument("--graph-layers", type=int, default=2)
    parser.add_argument("--company-name-dim", type=int, default=256)
    parser.add_argument("--no-company-name", dest="use_company_name", action="store_false", default=True)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    data = load_dat_tgn_sequences(
        args.data_dir,
        args.train_until,
        args.expand_duration,
        args.company_name_dim if args.use_company_name else 0,
    )
    print(
        f"Loaded data: users={data['user_cnt']} comps={data['comp_cnt']} jobs={data['job_cnt']} "
        f"test_users={len(data['test_users'])} train_until={data['train_until']}"
    )
    print(
        f"Train histories={len(data['histories'])} expanded_duration={data['expand_duration']} "
        f"expanded_events={data['expanded_event_count']}"
    )

    use_field_aux = args.field_aux_weight > 0 and data.get("field_aux_available", False)
    if args.field_aux_weight > 0 and not use_field_aux:
        print("Field auxiliary loss requested but job_aux.pickle is missing or incomplete; continuing without it.")
    if use_field_aux and args.horizon_aware_train:
        dataset = HorizonAwareEventWithFieldDataset(
            data["histories"], data["field_histories"], args.max_len, args.horizon
        )
        collate_fn = collate_events_with_field
        print(
            f"Horizon-aware training enabled: horizon={args.horizon}, fields={data.get('field_cnt', 0)} "
            f"field_weight={args.field_aux_weight}"
        )
    elif use_field_aux:
        dataset = CareerNextEventWithFieldDataset(data["histories"], data["field_histories"], args.max_len)
        collate_fn = collate_events_with_field
        print(f"Field auxiliary task enabled: fields={data.get('field_cnt', 0)} weight={args.field_aux_weight}")
    elif args.horizon_aware_train:
        dataset = HorizonAwareEventDataset(data["histories"], args.max_len, args.horizon)
        collate_fn = collate_events
        print(f"Horizon-aware training enabled: horizon={args.horizon}")
    else:
        dataset = CareerNextEventDataset(data["histories"], args.max_len)
        collate_fn = collate_events
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    print(f"Training items={len(dataset)}")
    if len(dataset) == 0:
        raise RuntimeError(
            "No training items were generated. If --horizon-aware-train is set, "
            "check --horizon and the training time span."
        )
    model = DurationAwareTernaryTGN(
        data["user_cnt"],
        data["comp_cnt"],
        data["job_cnt"],
        args.emb_dim,
        attn_heads=args.attention_heads,
        triple_neg=args.triple_neg,
        dropout=args.dropout,
        company_name_dim=args.company_name_dim,
        use_company_name=args.use_company_name,
        field_cnt=data.get("field_cnt", 0) if use_field_aux else 0,
        use_duration_time=args.use_duration_time,
        use_temporal_attention=args.use_temporal_attention,
        use_ternary_fusion=args.use_ternary_fusion,
        contrast_temperature=args.contrast_tau,
        graph_backbone=args.graph_backbone,
        graph_layers=args.graph_layers,
    ).to(device)
    model.set_frequency_priors(data["comp_freq"], data["job_freq"])
    model.set_company_name_features(data.get("company_name_features"))
    model.set_company_seen_mask(data.get("comp_seen_mask"))
    priors = build_structured_priors(data, args.prior_topk, args.user_prior_topk, args.prior_decay)
    model.set_structured_priors(priors)
    comp_candidate_mask = None
    if data.get("comp_seen_mask") is not None:
        comp_candidate_mask = torch.as_tensor(data["comp_seen_mask"], dtype=torch.bool, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    os.makedirs(args.out_dir, exist_ok=True)
    metrics_path = os.path.join(args.out_dir, "metrics.csv")
    best_path = os.path.join(args.out_dir, "best_dat_tgn.pt")
    best_mrr = -1.0
    config = vars(args).copy()
    config.update({
        "engine": "DAT_TGN_MASTER_WITH_STRUCTURED_PRIORS+COMPANY_NAME_COLDSTART",
        "data_stats": {
            "users": data["user_cnt"],
            "companies": data["comp_cnt"],
            "jobs": data["job_cnt"],
            "fields": data.get("field_cnt", 0),
            "test_users": len(data["test_users"]),
            "train_until": data["train_until"],
            "training_items": len(dataset),
            "expanded_event_count": data["expanded_event_count"],
            "expand_duration": data["expand_duration"],
            "use_duration_time": args.use_duration_time,
            "use_temporal_attention": args.use_temporal_attention,
            "use_ternary_fusion": args.use_ternary_fusion,
            "triple_neg": args.triple_neg,
            "contrast_temperature": args.contrast_tau,
            "attention_heads": args.attention_heads,
            "company_name_dim": data.get("company_name_dim", 0),
            "has_company_name_features": data.get("company_name_features") is not None,
        },
        "history_memory_residual": {
            "decay": float(getattr(model, "history_memory_decay", 0.0)),
            "comp_scale_init": float(os.environ.get("DAT_TGN_HISTORY_COMP_SCALE_INIT", "-5.0")),
            "job_scale_init": float(os.environ.get("DAT_TGN_HISTORY_JOB_SCALE_INIT", "-5.0")),
            "default_mode": "weak_residual_for_ablation; set env vars to enable stronger memory residual",
        },
    })
    print("ENGINE=DAT_TGN_MASTER_WITH_STRUCTURED_PRIORS+COMPANY_NAME_COLDSTART")
    print(f"Saved config to {save_run_config(args.out_dir, config)}")

    with open(metrics_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "loss", "avg_mrr", "avg_hits1", "avg_hits3", "avg_hits5", "avg_hits10",
                         "company_mrr", "company_hits1", "company_hits3", "company_hits5", "company_hits10",
                         "company_seen_mrr", "company_seen_hits10",
                         "company_unseen_mrr", "company_unseen_hits10",
                         "job_mrr", "job_hits1", "job_hits3", "job_hits5", "job_hits10",
                         "company_labels", "company_seen_labels", "company_unseen_labels", "job_labels",
                         "field_mrr", "field_hits10", "field_labels",
                         "job_changed_mrr", "job_changed_hits10", "job_changed_labels",
                         "job_unchanged_mrr", "job_unchanged_hits10", "job_unchanged_labels"])

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for batch in loader:
            if use_field_aux:
                users, comps, jobs, durs, gaps, lengths, target_c, target_j, target_field = batch
            else:
                users, comps, jobs, durs, gaps, lengths, target_c, target_j = batch
                target_field = None
            users = users.to(device)
            comps = comps.to(device)
            jobs = jobs.to(device)
            durs = durs.to(device)
            gaps = gaps.to(device)
            lengths = lengths.to(device)
            target_c = target_c.to(device)
            target_j = target_j.to(device)
            if target_field is not None:
                target_field = target_field.to(device)

            if use_field_aux:
                comp_logits, job_logits, user_logits, dyn_u, aux_logits = model(
                    users, comps, jobs, durs, gaps, lengths, return_aux_logits=True
                )
            else:
                comp_logits, job_logits, user_logits, dyn_u = model(users, comps, jobs, durs, gaps, lengths)
                aux_logits = {}
            if comp_candidate_mask is None:
                comp_loss = F.cross_entropy(comp_logits, target_c)
            else:
                masked_comp_logits = comp_logits.masked_fill(
                    ~comp_candidate_mask.view(1, -1), torch.finfo(comp_logits.dtype).min
                )
                comp_loss = F.cross_entropy(masked_comp_logits, target_c)
            job_loss = F.cross_entropy(job_logits, target_j)
            field_loss = (
                F.cross_entropy(aux_logits["field_logits"], target_field)
                if use_field_aux else comp_loss.new_tensor(0.0)
            )
            user_loss = F.cross_entropy(user_logits, users)
            triple_loss = model.triple_contrastive_loss(dyn_u, target_c, target_j, users, comp_candidate_mask)
            comp_margin_loss = model.sampled_margin_loss(
                comp_logits, target_c, neg_samples=args.margin_neg, margin=args.margin,
                hard_fraction=args.hard_neg_fraction, candidate_mask=comp_candidate_mask,
            )
            job_margin_loss = model.sampled_margin_loss(
                job_logits, target_j, neg_samples=args.margin_neg, margin=args.margin,
                hard_fraction=args.hard_neg_fraction,
            )
            loss = (
                args.comp_weight * comp_loss
                + args.job_weight * job_loss
                + args.user_weight * user_loss
                + args.triple_weight * triple_loss
                + args.comp_margin_weight * comp_margin_loss
                + args.job_margin_weight * job_margin_loss
                + args.field_aux_weight * field_loss
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += float(loss.item())

        avg_loss = total_loss / max(len(loader), 1)
        metrics = evaluate(model, data, device, args.max_len, args.horizon, args.eval_batch_size)
        print(f"epoch={epoch} loss={avg_loss:.4f} avg_mrr={metrics['avg_mrr']:.4f} "
              f"c_h1/h5/h10={metrics['company_hits1']:.2f}/{metrics['company_hits5']:.2f}/{metrics['company_hits10']:.2f} "
              f"j_h1/h5/h10={metrics['job_hits1']:.2f}/{metrics['job_hits5']:.2f}/{metrics['job_hits10']:.2f} "
              f"avg_h10={metrics['avg_hits10']:.4f}")

        with open(metrics_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch, round(avg_loss, 6), metrics["avg_mrr"], metrics["avg_hits1"], metrics["avg_hits3"],
                metrics["avg_hits5"], metrics["avg_hits10"],
                metrics["company_mrr"], metrics["company_hits1"], metrics["company_hits3"],
                metrics["company_hits5"], metrics["company_hits10"],
                metrics["company_seen_mrr"], metrics["company_seen_hits10"],
                metrics["company_unseen_mrr"], metrics["company_unseen_hits10"],
                metrics["job_mrr"], metrics["job_hits1"], metrics["job_hits3"],
                metrics["job_hits5"], metrics["job_hits10"], metrics["company_labels"],
                metrics["company_seen_labels"], metrics["company_unseen_labels"], metrics["job_labels"],
                metrics.get("field_mrr", 0.0), metrics.get("field_hits10", 0.0), metrics.get("field_labels", 0),
                metrics.get("job_changed_mrr", 0.0), metrics.get("job_changed_hits10", 0.0),
                metrics.get("job_changed_labels", 0),
                metrics.get("job_unchanged_mrr", 0.0), metrics.get("job_unchanged_hits10", 0.0),
                metrics.get("job_unchanged_labels", 0),
            ])

        if metrics["avg_mrr"] > best_mrr:
            best_mrr = metrics["avg_mrr"]
            torch.save(model.state_dict(), best_path)

    print(f"Saved metrics to {metrics_path}")
    print(f"Saved best model to {best_path}")


if __name__ == "__main__":
    main()
