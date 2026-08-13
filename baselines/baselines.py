# -*- coding: utf-8 -*-
"""Baselines for DAT_TGN-format career trajectory data.

The script reads:
  ../dataset/long_term/train_data.pickle
  ../dataset/long_term/test_data.pickle

and evaluates company/job prediction with the same filtered ranking protocol used
by DAT_TGN.py: previously visited companies are removed from company ranks.
"""

import argparse
import csv
import json
import os
import pickle
import random
import sys
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


def _numpy_pickle_compat():
    """Allow pickles written by newer numpy to load under numpy 1.x."""
    sys.modules.setdefault("numpy._core", np.core)
    sys.modules.setdefault("numpy._core.multiarray", np.core.multiarray)


def load_dat_tgn_data(data_dir, train_until=None, test_user_limit=0):
    _numpy_pickle_compat()
    with open(os.path.join(data_dir, "train_data.pickle"), "rb") as f:
        train = pickle.load(f)["data"]
    with open(os.path.join(data_dir, "test_data.pickle"), "rb") as f:
        test = pickle.load(f)["data"]

    user_cnt, comp_cnt, job_cnt, time_cnt, train_job, train_comp, train_dur, train_start, app_times = train
    user_future_companies, user_future_jobs, test_user_seed = test
    if train_until is None:
        train_until = min(t for _, t in test_user_seed) - 1

    histories = {}
    for uid, comps in train_comp.items():
        jobs = train_job.get(uid, [])
        starts = train_start.get(uid, [])
        seq = []
        for c, j, t in zip(comps, jobs, starts):
            if t <= train_until:
                c_local = c - user_cnt if c >= user_cnt else c
                if 0 <= c_local < comp_cnt and 0 <= j < job_cnt:
                    seq.append((int(c_local), int(j), int(t)))
        if seq:
            histories[int(uid)] = seq

    test_users = [int(uid) for uid, _ in test_user_seed if int(uid) in histories]
    test_user_limit = int(test_user_limit or 0)
    if test_user_limit > 0 and len(test_users) > test_user_limit:
        test_users = test_users[:test_user_limit]
    return {
        "user_cnt": int(user_cnt),
        "comp_cnt": int(comp_cnt),
        "job_cnt": int(job_cnt),
        "time_cnt": int(time_cnt),
        "train_until": int(train_until),
        "histories": histories,
        "future_companies": user_future_companies,
        "future_jobs": user_future_jobs,
        "test_users": test_users,
        "user_id_offset": int(user_cnt),
    }


def mrr(ranks):
    return float(np.mean([1.0 / r for r in ranks])) if ranks else 0.0


def hits_at(ranks, k):
    return float(np.mean([r <= k for r in ranks]) * 100.0) if ranks else 0.0


def summarize(comp_ranks, job_ranks):
    cm = [mrr(comp_ranks), hits_at(comp_ranks, 1), hits_at(comp_ranks, 3), hits_at(comp_ranks, 5), hits_at(comp_ranks, 10)]
    jm = [mrr(job_ranks), hits_at(job_ranks, 1), hits_at(job_ranks, 3), hits_at(job_ranks, 5), hits_at(job_ranks, 10)]
    am = [(a + b) / 2.0 for a, b in zip(cm, jm)]
    keys = ["mrr", "hits1", "hits3", "hits5", "hits10"]
    out = {}
    for prefix, vals in [("company", cm), ("job", jm), ("avg", am)]:
        for k, v in zip(keys, vals):
            out[f"{prefix}_{k}"] = round(v, 6)
    out["company_labels"] = len(comp_ranks)
    out["job_labels"] = len(job_ranks)
    return out


def evaluate(data, scorer, horizon=1, batch_name=""):
    eval_time = data["train_until"] + horizon
    comp_ranks, job_ranks = [], []
    user_offset = data["user_id_offset"]

    for uid in data["test_users"]:
        comp_labels_global = data["future_companies"].get(uid, {}).get(eval_time, set())
        job_labels = data["future_jobs"].get(uid, {}).get(eval_time, set())
        if not comp_labels_global and not job_labels:
            continue

        comp_scores, job_scores = scorer(uid, data["histories"][uid])
        comp_scores = np.asarray(comp_scores, dtype=np.float32)
        job_scores = np.asarray(job_scores, dtype=np.float32)
        past_companies = np.array(sorted({c for c, _, _ in data["histories"][uid]}), dtype=np.int64)

        for c_global in comp_labels_global:
            c = int(c_global) - user_offset if int(c_global) >= user_offset else int(c_global)
            if 0 <= c < data["comp_cnt"]:
                pos = comp_scores[c]
                higher = int(np.sum(comp_scores > pos))
                past_higher = int(np.sum(comp_scores[past_companies] > pos)) if len(past_companies) else 0
                comp_ranks.append(higher - past_higher + 1)

        for j in job_labels:
            j = int(j)
            if 0 <= j < data["job_cnt"]:
                pos = job_scores[j]
                job_ranks.append(int(np.sum(job_scores > pos)) + 1)

    result = summarize(comp_ranks, job_ranks)
    result["model"] = batch_name or scorer.__class__.__name__
    result["horizon"] = horizon
    return result


class PopularityBaseline:
    def __init__(self, data):
        self.comp_scores = np.zeros(data["comp_cnt"], dtype=np.float32)
        self.job_scores = np.zeros(data["job_cnt"], dtype=np.float32)
        for seq in data["histories"].values():
            for c, j, _ in seq:
                self.comp_scores[c] += 1.0
                self.job_scores[j] += 1.0

    def __call__(self, uid, history):
        return self.comp_scores, self.job_scores


class MarkovBaseline:
    def __init__(self, data):
        self.pop = PopularityBaseline(data)
        self.last_comp_to_comp = defaultdict(Counter)
        self.last_job_to_comp = defaultdict(Counter)
        self.last_comp_to_job = defaultdict(Counter)
        self.last_job_to_job = defaultdict(Counter)
        for seq in data["histories"].values():
            for (pc, pj, _), (c, j, _) in zip(seq[:-1], seq[1:]):
                self.last_comp_to_comp[pc][c] += 1
                self.last_job_to_comp[pj][c] += 1
                self.last_comp_to_job[pc][j] += 1
                self.last_job_to_job[pj][j] += 1

    @staticmethod
    def _add_counter(scores, counter, weight):
        for k, v in counter.items():
            scores[k] += weight * v

    def __call__(self, uid, history):
        last_c, last_j, _ = history[-1]
        comp_scores = self.pop.comp_scores * 1e-4
        job_scores = self.pop.job_scores * 1e-4
        comp_scores = comp_scores.copy()
        job_scores = job_scores.copy()
        self._add_counter(comp_scores, self.last_comp_to_comp.get(last_c, {}), 1.0)
        self._add_counter(comp_scores, self.last_job_to_comp.get(last_j, {}), 1.0)
        self._add_counter(job_scores, self.last_comp_to_job.get(last_c, {}), 1.0)
        self._add_counter(job_scores, self.last_job_to_job.get(last_j, {}), 1.0)
        return comp_scores, job_scores


def _add_counter(scores, counter, weight):
    for k, v in counter.items():
        if 0 <= int(k) < len(scores):
            scores[int(k)] += float(weight) * float(v)


def _stage_bucket(prefix_len):
    if prefix_len <= 2:
        return 0
    if prefix_len <= 5:
        return 1
    if prefix_len <= 10:
        return 2
    return 3


def _gap_bucket(gap):
    gap = int(gap)
    if gap <= 1:
        return 0
    if gap <= 3:
        return 1
    if gap <= 7:
        return 2
    return 3


class NEMOBaseline:
    """Contextual career-transition baseline inspired by NEMO-style next-move models."""

    def __init__(self, data, decay=0.72):
        self.pop = PopularityBaseline(data)
        self.decay = float(decay)
        self.comp_to_comp = defaultdict(Counter)
        self.job_to_comp = defaultdict(Counter)
        self.comp_to_job = defaultdict(Counter)
        self.job_to_job = defaultdict(Counter)
        self.pair_to_comp = defaultdict(Counter)
        self.pair_to_job = defaultdict(Counter)
        for seq in data["histories"].values():
            for (pc, pj, _), (c, j, _) in zip(seq[:-1], seq[1:]):
                self.comp_to_comp[pc][c] += 1
                self.job_to_comp[pj][c] += 1
                self.comp_to_job[pc][j] += 1
                self.job_to_job[pj][j] += 1
                self.pair_to_comp[(pc, pj)][c] += 1
                self.pair_to_job[(pc, pj)][j] += 1

    def __call__(self, uid, history):
        comp_scores = self.pop.comp_scores.astype(np.float32).copy() * 1e-5
        job_scores = self.pop.job_scores.astype(np.float32).copy() * 1e-5
        seq_len = len(history)
        for pos, (c, j, _) in enumerate(history):
            w = self.decay ** max(seq_len - pos - 1, 0)
            _add_counter(comp_scores, self.comp_to_comp.get(c, {}), 0.7 * w)
            _add_counter(comp_scores, self.job_to_comp.get(j, {}), 1.0 * w)
            _add_counter(job_scores, self.comp_to_job.get(c, {}), 0.7 * w)
            _add_counter(job_scores, self.job_to_job.get(j, {}), 1.0 * w)
            _add_counter(comp_scores, self.pair_to_comp.get((c, j), {}), 1.2 * w)
            _add_counter(job_scores, self.pair_to_job.get((c, j), {}), 1.2 * w)
        last_c, last_j, _ = history[-1]
        comp_scores[last_c] += 0.25
        job_scores[last_j] += 0.25
        return comp_scores, job_scores


class HCPNNBaseline:
    """Hierarchical career-path baseline using suffix paths and career-stage priors."""

    def __init__(self, data):
        self.pop = PopularityBaseline(data)
        self.cc_bigram = defaultdict(Counter)
        self.jj_bigram = defaultdict(Counter)
        self.cj_bigram_comp = defaultdict(Counter)
        self.cj_bigram_job = defaultdict(Counter)
        self.stage_comp = defaultdict(Counter)
        self.stage_job = defaultdict(Counter)
        self.last_comp_to_comp = defaultdict(Counter)
        self.last_job_to_job = defaultdict(Counter)
        for seq in data["histories"].values():
            for i in range(1, len(seq)):
                pc, pj, _ = seq[i - 1]
                c, j, _ = seq[i]
                stage = _stage_bucket(i)
                self.stage_comp[stage][c] += 1
                self.stage_job[stage][j] += 1
                self.last_comp_to_comp[pc][c] += 1
                self.last_job_to_job[pj][j] += 1
                if i >= 2:
                    ppc, ppj, _ = seq[i - 2]
                    self.cc_bigram[(ppc, pc)][c] += 1
                    self.jj_bigram[(ppj, pj)][j] += 1
                    self.cj_bigram_comp[(pc, pj)][c] += 1
                    self.cj_bigram_job[(pc, pj)][j] += 1

    def __call__(self, uid, history):
        comp_scores = self.pop.comp_scores.astype(np.float32).copy() * 1e-5
        job_scores = self.pop.job_scores.astype(np.float32).copy() * 1e-5
        stage = _stage_bucket(len(history))
        _add_counter(comp_scores, self.stage_comp.get(stage, {}), 0.15)
        _add_counter(job_scores, self.stage_job.get(stage, {}), 0.15)
        last_c, last_j, _ = history[-1]
        _add_counter(comp_scores, self.last_comp_to_comp.get(last_c, {}), 0.8)
        _add_counter(job_scores, self.last_job_to_job.get(last_j, {}), 0.8)
        _add_counter(comp_scores, self.cj_bigram_comp.get((last_c, last_j), {}), 1.0)
        _add_counter(job_scores, self.cj_bigram_job.get((last_c, last_j), {}), 1.0)
        if len(history) >= 2:
            prev_c, prev_j, _ = history[-2]
            _add_counter(comp_scores, self.cc_bigram.get((prev_c, last_c), {}), 1.2)
            _add_counter(job_scores, self.jj_bigram.get((prev_j, last_j), {}), 1.2)
        return comp_scores, job_scores


class AHEADBaseline:
    """Attentive heterogeneous career graph baseline over user-company-job neighborhoods."""

    def __init__(self, data, decay=0.8):
        self.pop = PopularityBaseline(data)
        self.decay = float(decay)
        self.job_to_comp = defaultdict(Counter)
        self.comp_to_job = defaultdict(Counter)
        self.comp_to_comp = defaultdict(Counter)
        self.job_to_job = defaultdict(Counter)
        for seq in data["histories"].values():
            for c, j, _ in seq:
                self.job_to_comp[j][c] += 1
                self.comp_to_job[c][j] += 1
            for (pc, pj, _), (c, j, _) in zip(seq[:-1], seq[1:]):
                self.comp_to_comp[pc][c] += 1
                self.job_to_job[pj][j] += 1

    def __call__(self, uid, history):
        comp_scores = self.pop.comp_scores.astype(np.float32).copy() * 1e-6
        job_scores = self.pop.job_scores.astype(np.float32).copy() * 1e-6
        seq_len = len(history)
        for pos, (c, j, _) in enumerate(history):
            recency = self.decay ** max(seq_len - pos - 1, 0)
            attention = recency / max(np.sqrt(pos + 1), 1.0)
            _add_counter(comp_scores, self.job_to_comp.get(j, {}), attention)
            _add_counter(job_scores, self.comp_to_job.get(c, {}), attention)
            _add_counter(comp_scores, self.comp_to_comp.get(c, {}), 0.5 * attention)
            _add_counter(job_scores, self.job_to_job.get(j, {}), 0.5 * attention)
        return comp_scores, job_scores


class TACTPBaseline:
    """Time-aware career trajectory baseline with gap buckets and target-time priors."""

    def __init__(self, data, horizon=1):
        self.pop = PopularityBaseline(data)
        self.eval_time = int(data["train_until"]) + int(horizon)
        self.time_comp = defaultdict(Counter)
        self.time_job = defaultdict(Counter)
        self.gap_job_to_comp = defaultdict(Counter)
        self.gap_comp_to_job = defaultdict(Counter)
        self.gap_pair_to_comp = defaultdict(Counter)
        self.gap_pair_to_job = defaultdict(Counter)
        for seq in data["histories"].values():
            for c, j, t in seq:
                self.time_comp[t][c] += 1
                self.time_job[t][j] += 1
            for (pc, pj, pt), (c, j, t) in zip(seq[:-1], seq[1:]):
                bucket = _gap_bucket(t - pt)
                self.gap_job_to_comp[(pj, bucket)][c] += 1
                self.gap_comp_to_job[(pc, bucket)][j] += 1
                self.gap_pair_to_comp[(pc, pj, bucket)][c] += 1
                self.gap_pair_to_job[(pc, pj, bucket)][j] += 1

    def __call__(self, uid, history):
        comp_scores = self.pop.comp_scores.astype(np.float32).copy() * 1e-5
        job_scores = self.pop.job_scores.astype(np.float32).copy() * 1e-5
        last_c, last_j, last_t = history[-1]
        bucket = _gap_bucket(self.eval_time - last_t)
        for dt, w in [(0, 0.15), (-1, 0.08), (1, 0.05)]:
            _add_counter(comp_scores, self.time_comp.get(self.eval_time + dt, {}), w)
            _add_counter(job_scores, self.time_job.get(self.eval_time + dt, {}), w)
        _add_counter(comp_scores, self.gap_job_to_comp.get((last_j, bucket), {}), 1.0)
        _add_counter(job_scores, self.gap_comp_to_job.get((last_c, bucket), {}), 1.0)
        _add_counter(comp_scores, self.gap_pair_to_comp.get((last_c, last_j, bucket), {}), 1.2)
        _add_counter(job_scores, self.gap_pair_to_job.get((last_c, last_j, bucket), {}), 1.2)
        return comp_scores, job_scores


class CENETLiteBaseline:
    """Historical-contrastive TKG baseline adapted from CENET's recurrence idea."""

    def __init__(self, data, decay=0.8):
        self.pop = PopularityBaseline(data)
        self.decay = float(decay)
        self.user_comp = defaultdict(Counter)
        self.user_job = defaultdict(Counter)
        self.job_to_comp = defaultdict(Counter)
        self.comp_to_job = defaultdict(Counter)
        self.comp_job_to_comp = defaultdict(Counter)
        self.comp_job_to_job = defaultdict(Counter)
        for uid, seq in data["histories"].items():
            for c, j, _ in seq:
                self.user_comp[uid][c] += 1
                self.user_job[uid][j] += 1
                self.job_to_comp[j][c] += 1
                self.comp_to_job[c][j] += 1
            for (pc, pj, _), (c, j, _) in zip(seq[:-1], seq[1:]):
                self.comp_job_to_comp[(pc, pj)][c] += 1
                self.comp_job_to_job[(pc, pj)][j] += 1

    def __call__(self, uid, history):
        comp_scores = self.pop.comp_scores.astype(np.float32).copy() * 1e-6
        job_scores = self.pop.job_scores.astype(np.float32).copy() * 1e-6
        seq_len = len(history)
        for pos, (c, j, _) in enumerate(history):
            w = self.decay ** max(seq_len - pos - 1, 0)
            comp_scores[c] += 0.4 * w
            job_scores[j] += 0.4 * w
            _add_counter(comp_scores, self.job_to_comp.get(j, {}), 0.35 * w)
            _add_counter(job_scores, self.comp_to_job.get(c, {}), 0.35 * w)
        last_c, last_j, _ = history[-1]
        _add_counter(comp_scores, self.comp_job_to_comp.get((last_c, last_j), {}), 1.0)
        _add_counter(job_scores, self.comp_job_to_job.get((last_c, last_j), {}), 1.0)
        _add_counter(comp_scores, self.user_comp.get(uid, {}), 0.2)
        _add_counter(job_scores, self.user_job.get(uid, {}), 0.2)
        return comp_scores, job_scores


class EdgeBankBaseline:
    def __init__(self, data, decay=0.85):
        self.pop = PopularityBaseline(data)
        self.decay = decay
        self.uc = defaultdict(dict)
        self.uj = defaultdict(dict)
        max_t = max(t for seq in data["histories"].values() for _, _, t in seq)
        for uid, seq in data["histories"].items():
            for c, j, t in seq:
                score = decay ** max(max_t - t, 0)
                self.uc[uid][c] = max(self.uc[uid].get(c, 0.0), score)
                self.uj[uid][j] = max(self.uj[uid].get(j, 0.0), score)

    def __call__(self, uid, history):
        comp_scores = self.pop.comp_scores.astype(np.float32) * 1e-6
        job_scores = self.pop.job_scores.astype(np.float32) * 1e-6
        comp_scores = comp_scores.copy()
        job_scores = job_scores.copy()
        for c, s in self.uc.get(uid, {}).items():
            comp_scores[c] += 1.0 + s
        for j, s in self.uj.get(uid, {}).items():
            job_scores[j] += 1.0 + s
        return comp_scores, job_scores


class NextEventDataset(Dataset):
    def __init__(self, histories, max_len):
        self.items = []
        self.max_len = max_len
        for uid, seq in histories.items():
            for i in range(1, len(seq)):
                prefix = seq[max(0, i - max_len):i]
                self.items.append((uid, prefix, seq[i][0], seq[i][1]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def collate_next_event(batch):
    lengths = torch.tensor([len(x[1]) for x in batch], dtype=torch.long)
    max_len = int(lengths.max().item())
    users = torch.tensor([x[0] for x in batch], dtype=torch.long)
    comps = torch.zeros(len(batch), max_len, dtype=torch.long)
    jobs = torch.zeros(len(batch), max_len, dtype=torch.long)
    target_c = torch.tensor([x[2] for x in batch], dtype=torch.long)
    target_j = torch.tensor([x[3] for x in batch], dtype=torch.long)
    for row, (_, prefix, _, _) in enumerate(batch):
        for col, (c, j, _) in enumerate(prefix):
            comps[row, col] = c
            jobs[row, col] = j
    return users, comps, jobs, lengths, target_c, target_j


class SeqModel(nn.Module):
    def __init__(self, user_cnt, comp_cnt, job_cnt, emb_dim, kind="lstm", max_len=30):
        super().__init__()
        self.kind = kind
        self.comp_emb = nn.Embedding(comp_cnt, emb_dim)
        self.job_emb = nn.Embedding(job_cnt, emb_dim)
        self.pos_emb = nn.Embedding(max_len + 1, emb_dim)
        if kind == "transformer":
            layer = nn.TransformerEncoderLayer(emb_dim, nhead=4, dim_feedforward=emb_dim * 4, batch_first=True)
            self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        elif kind == "gru":
            self.encoder = nn.GRU(emb_dim, emb_dim, batch_first=True)
        else:
            self.encoder = nn.LSTM(emb_dim, emb_dim, batch_first=True)
        self.comp_head = nn.Linear(emb_dim, comp_cnt)
        self.job_head = nn.Linear(emb_dim, job_cnt)

    def encode(self, comps, jobs, lengths):
        bsz, seq_len = comps.shape
        pos = torch.arange(seq_len, device=comps.device).unsqueeze(0).expand(bsz, seq_len)
        x = self.comp_emb(comps) + self.job_emb(jobs) + self.pos_emb(pos)
        if self.kind == "transformer":
            mask = torch.arange(seq_len, device=comps.device).unsqueeze(0) >= lengths.to(comps.device).unsqueeze(1)
            h = self.encoder(x, src_key_padding_mask=mask)
            return h[torch.arange(bsz, device=comps.device), lengths.to(comps.device) - 1]
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        if self.kind == "gru":
            _, h = self.encoder(packed)
        else:
            _, (h, _) = self.encoder(packed)
        return h[-1]

    def forward(self, comps, jobs, lengths):
        h = self.encode(comps, jobs, lengths)
        return self.comp_head(h), self.job_head(h)


class NeuralSeqScorer:
    def __init__(self, data, kind, args):
        self.device = torch.device(args.device)
        self.max_len = args.max_len
        self.model = SeqModel(data["user_cnt"], data["comp_cnt"], data["job_cnt"], args.emb_dim, kind, args.max_len).to(self.device)
        ds = NextEventDataset(data["histories"], args.max_len)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_next_event)
        opt = torch.optim.Adam(self.model.parameters(), lr=args.lr)
        self.model.train()
        for epoch in range(args.epochs):
            total = 0.0
            for _, comps, jobs, lengths, target_c, target_j in loader:
                comps, jobs, lengths = comps.to(self.device), jobs.to(self.device), lengths.to(self.device)
                target_c, target_j = target_c.to(self.device), target_j.to(self.device)
                c_logits, j_logits = self.model(comps, jobs, lengths)
                loss = F.cross_entropy(c_logits, target_c) + F.cross_entropy(j_logits, target_j)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                opt.step()
                total += float(loss.item())
            print(f"{kind} epoch {epoch + 1}/{args.epochs} loss={total / max(len(loader), 1):.4f}")
        self.model.eval()

    def __call__(self, uid, history):
        prefix = history[-self.max_len:]
        comps = torch.tensor([[c for c, _, _ in prefix]], dtype=torch.long, device=self.device)
        jobs = torch.tensor([[j for _, j, _ in prefix]], dtype=torch.long, device=self.device)
        lengths = torch.tensor([len(prefix)], dtype=torch.long, device=self.device)
        with torch.no_grad():
            c_logits, j_logits = self.model(comps, jobs, lengths)
        return c_logits.squeeze(0).cpu().numpy(), j_logits.squeeze(0).cpu().numpy()


class DistMultModel(nn.Module):
    def __init__(self, user_cnt, comp_cnt, job_cnt, emb_dim):
        super().__init__()
        self.user = nn.Embedding(user_cnt, emb_dim)
        self.comp = nn.Embedding(comp_cnt, emb_dim)
        self.job = nn.Embedding(job_cnt, emb_dim)

    def score(self, u, c, j):
        return torch.sum(self.user(u) * self.comp(c) * self.job(j), dim=-1)


class DistMultScorer:
    def __init__(self, data, args):
        self.device = torch.device(args.device)
        self.model = DistMultModel(data["user_cnt"], data["comp_cnt"], data["job_cnt"], args.emb_dim).to(self.device)
        triples = [(uid, c, j) for uid, seq in data["histories"].items() for c, j, _ in seq]
        loader = DataLoader(triples, batch_size=args.batch_size, shuffle=True)
        opt = torch.optim.Adam(self.model.parameters(), lr=args.lr)
        for epoch in range(args.epochs):
            total = 0.0
            for u, c, j in loader:
                u, c, j = u.to(self.device), c.to(self.device), j.to(self.device)
                neg_c = torch.randint(data["comp_cnt"], c.shape, device=self.device)
                neg_j = torch.randint(data["job_cnt"], j.shape, device=self.device)
                pos = self.model.score(u, c, j)
                loss_c = F.softplus(self.model.score(u, neg_c, j) - pos).mean()
                loss_j = F.softplus(self.model.score(u, c, neg_j) - pos).mean()
                loss = loss_c + loss_j
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += float(loss.item())
            print(f"distmult epoch {epoch + 1}/{args.epochs} loss={total / max(len(loader), 1):.4f}")
        self.model.eval()

    def __call__(self, uid, history):
        last_c, last_j, _ = history[-1]
        with torch.no_grad():
            u = self.model.user(torch.tensor(uid, device=self.device))
            rel = self.model.job(torch.tensor(last_j, device=self.device))
            comp_scores = torch.matmul(self.model.comp.weight, u * rel)
            comp = self.model.comp(torch.tensor(last_c, device=self.device))
            job_scores = torch.matmul(self.model.job.weight, u * comp)
        return comp_scores.cpu().numpy(), job_scores.cpu().numpy()


def write_results(results, out_csv, out_json):
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    fields = ["model", "horizon", "avg_mrr", "avg_hits1", "avg_hits3", "avg_hits5", "avg_hits10",
              "company_mrr", "company_hits1", "company_hits3", "company_hits5", "company_hits10",
              "job_mrr", "job_hits1", "job_hits3", "job_hits5", "job_hits10", "company_labels", "job_labels"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in results:
            writer.writerow({k: row.get(k, "") for k in fields})
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Run baselines on DAT_TGN-format data.")
    root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    parser.add_argument("--data-dir", default=os.path.join(root, "dataset", "long_term"))
    parser.add_argument(
        "--models",
        nargs="+",
        default=["popular", "markov", "edgebank", "nemo", "hcpnn", "ahead", "tactp", "cenet", "gru", "lstm", "transformer", "distmult"],
        choices=["popular", "markov", "edgebank", "nemo", "hcpnn", "ahead", "tactp", "cenet", "gru", "lstm", "transformer", "distmult"],
    )
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--train-until", type=int, default=None)
    parser.add_argument("--test-user-limit", type=int, default=int(os.environ.get("DAT_TGN_TEST_USER_LIMIT", "0") or 0))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--emb-dim", type=int, default=128)
    parser.add_argument("--max-len", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=1024)
    parser.add_argument("--out-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "baseline_results"))
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    data = load_dat_tgn_data(args.data_dir, args.train_until, args.test_user_limit)
    print(f"Loaded DAT_TGN data: users={data['user_cnt']} comps={data['comp_cnt']} jobs={data['job_cnt']} "
          f"test_users={len(data['test_users'])} train_until={data['train_until']}")

    factories = {
        "popular": lambda: PopularityBaseline(data),
        "markov": lambda: MarkovBaseline(data),
        "edgebank": lambda: EdgeBankBaseline(data),
        "nemo": lambda: NEMOBaseline(data),
        "hcpnn": lambda: HCPNNBaseline(data),
        "ahead": lambda: AHEADBaseline(data),
        "tactp": lambda: TACTPBaseline(data, args.horizon),
        "cenet": lambda: CENETLiteBaseline(data),
        "gru": lambda: NeuralSeqScorer(data, "gru", args),
        "lstm": lambda: NeuralSeqScorer(data, "lstm", args),
        "transformer": lambda: NeuralSeqScorer(data, "transformer", args),
        "distmult": lambda: DistMultScorer(data, args),
    }

    results = []
    for name in args.models:
        print(f"\nRunning baseline: {name}")
        scorer = factories[name]()
        row = evaluate(data, scorer, horizon=args.horizon, batch_name=name)
        results.append(row)
        print(row)

    out_csv = os.path.join(args.out_dir, "baseline_metrics.csv")
    out_json = os.path.join(args.out_dir, "baseline_metrics.json")
    write_results(results, out_csv, out_json)
    print(f"\nSaved metrics to {out_csv}")


if __name__ == "__main__":
    main()
