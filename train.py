"""Train and evaluate DAT-TGN with the paper experiment configuration."""

import csv
import os

import torch
from tqdm import tqdm


def run():
    from torch.utils.data import DataLoader
    from DAT_TGN import (
        CareerNextEventDataset,
        CareerNextEventWithAuxDataset,
        CareerNextEventWithFieldDataset,
        DurationAwareTernaryTGN,
        HorizonAwareEventDataset,
        HorizonAwareEventWithAuxDataset,
        HorizonAwareEventWithFieldDataset,
        HorizonAwareMultiLabelEventDataset,
        build_candidate_tables,
        build_structured_priors,
        collate_events,
        collate_events_with_aux,
        collate_events_with_field,
        collate_multilabel_events,
        evaluate,
        evaluate_global_stream,
        first_positive,
        load_dat_tgn_sequences,
        multi_positive_nll,
        save_run_config,
        train_global_stream_epoch,
        weighted_cross_entropy,
    )

    root_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.normpath(
        os.environ.get("DAT_TGN_DATA_DIR", os.path.join(root_dir, "dataset", "long_term"))
    )
    epochs = int(os.environ.get("DAT_TGN_EPOCHS", "30"))
    batch_size = int(os.environ.get("DAT_TGN_TRAIN_BATCH", "256"))
    emb = int(os.environ.get("DAT_TGN_EMB_DIM", "256"))
    max_len = int(os.environ.get("DAT_TGN_MAX_LEN", "20"))
    lr = float(os.environ.get("DAT_TGN_LR", "0.0003"))
    triple_weight = float(os.environ.get("DAT_TGN_TRIPLE_WEIGHT", "0.1"))
    triple_neg = int(os.environ.get("DAT_TGN_TRIPLE_NEG", "5"))
    contrast_temperature = float(os.environ.get("DAT_TGN_CONTRAST_TAU", "0.2"))
    user_weight = float(os.environ.get("DAT_TGN_USER_WEIGHT", "0.02"))
    comp_weight = float(os.environ.get("DAT_TGN_COMP_WEIGHT", "1.0"))
    job_weight = float(os.environ.get("DAT_TGN_JOB_WEIGHT", "3.0"))
    field_aux_weight = float(os.environ.get("DAT_TGN_FIELD_AUX_WEIGHT", "0.1"))
    stage_aux_weight = float(os.environ.get("DAT_TGN_STAGE_AUX_WEIGHT", "0.3"))
    job_change_weight = float(os.environ.get("DAT_TGN_JOB_CHANGE_WEIGHT", "0.2"))
    comp_margin_weight = float(os.environ.get("DAT_TGN_COMP_MARGIN_WEIGHT", "1.0"))
    job_margin_weight = float(os.environ.get("DAT_TGN_JOB_MARGIN_WEIGHT", "0.1"))
    margin_neg = int(os.environ.get("DAT_TGN_MARGIN_NEG", "80"))
    margin = float(os.environ.get("DAT_TGN_MARGIN", "0.5"))
    hard_neg_fraction = float(os.environ.get("DAT_TGN_HARD_NEG_FRACTION", "0.75"))
    prior_topk = int(os.environ.get("DAT_TGN_PRIOR_TOPK", "64"))
    user_prior_topk = int(os.environ.get("DAT_TGN_USER_PRIOR_TOPK", "16"))
    prior_decay = float(os.environ.get("DAT_TGN_PRIOR_DECAY", "0.85"))
    best_metric_name = os.environ.get("DAT_TGN_BEST_METRIC", "balanced_changed_mrr")
    early_stop_patience = int(os.environ.get("DAT_TGN_EARLY_STOP_PATIENCE", "6"))
    min_epochs = int(os.environ.get("DAT_TGN_MIN_EPOCHS", "3"))
    eval_before_train = os.environ.get("DAT_TGN_EVAL_BEFORE_TRAIN", "1") != "0"
    dropout = float(os.environ.get("DAT_TGN_DROPOUT", "0.1"))
    attn_heads = int(os.environ.get("DAT_TGN_ATTENTION_HEADS", "4"))
    horizon = int(os.environ.get("DAT_TGN_HORIZON", "1"))
    horizon_aware_train = os.environ.get("DAT_TGN_HORIZON_AWARE_TRAIN", "1") != "0"
    eval_batch_size = int(os.environ.get("DAT_TGN_TEST_BATCH", "512"))
    expand_duration = os.environ.get("DAT_TGN_EXPAND_DURATION", "1") != "0"
    use_company_name = os.environ.get("DAT_TGN_USE_COMPANY_NAME", "1") != "0"
    company_name_dim = int(os.environ.get("DAT_TGN_COMPANY_NAME_DIM", "256"))
    use_job_text = os.environ.get("DAT_TGN_USE_JOB_TEXT", "1") != "0"
    use_job_transition = os.environ.get("DAT_TGN_USE_JOB_TRANSITION", "0") != "0"
    job_text_dim = int(os.environ.get("DAT_TGN_JOB_TEXT_DIM", "256"))
    job_label_smoothing = float(os.environ.get("DAT_TGN_JOB_LABEL_SMOOTHING", "0.05"))
    job_class_balance = os.environ.get("DAT_TGN_JOB_CLASS_BALANCE", "1") != "0"
    multi_label_train = os.environ.get("DAT_TGN_MULTI_LABEL_TRAIN", "1") != "0"
    global_memory_train = os.environ.get("DAT_TGN_GLOBAL_MEMORY_TRAIN", "0") != "0"
    global_memory_eval = os.environ.get("DAT_TGN_GLOBAL_MEMORY_EVAL", "0") != "0"
    global_memory_init = os.environ.get("DAT_TGN_GLOBAL_MEMORY_INIT", "embedding").strip().lower()
    mask_unseen_negatives = os.environ.get("DAT_TGN_MASK_UNSEEN_NEGATIVES", "1") != "0"
    zero_unseen_company_embedding = os.environ.get("DAT_TGN_ZERO_UNSEEN_COMP_EMB", "1") != "0"
    use_frequency_priors = os.environ.get("DAT_TGN_USE_FREQ_PRIOR", "1") != "0"
    use_structured_priors = os.environ.get("DAT_TGN_USE_STRUCTURED_PRIORS", "1") != "0"
    use_graph_attention = os.environ.get("DAT_TGN_USE_GRAPH_ATTENTION", "1") != "0"
    use_duration_time = os.environ.get("DAT_TGN_USE_DURATION_TIME", "1") != "0"
    use_temporal_attention = os.environ.get("DAT_TGN_USE_TEMPORAL_ATTENTION", "1") != "0"
    use_ternary_fusion = os.environ.get("DAT_TGN_USE_TERNARY_FUSION", "1") != "0"
    graph_backbone = os.environ.get("DAT_TGN_GRAPH_BACKBONE", "tgn").strip().lower()
    if graph_backbone in {"graphsage", "sage"}:
        graph_backbone = "sage"
    graph_layers = int(os.environ.get("DAT_TGN_GRAPH_LAYERS", "2"))
    candidate_eval = os.environ.get("DAT_TGN_CANDIDATE_EVAL", "0") != "0"
    candidate_global_k = int(os.environ.get("DAT_TGN_CANDIDATE_GLOBAL_K", "2000"))
    candidate_user_k = int(os.environ.get("DAT_TGN_CANDIDATE_USER_K", "50"))
    candidate_comp_k = int(os.environ.get("DAT_TGN_CANDIDATE_COMP_K", "300"))
    candidate_job_k = int(os.environ.get("DAT_TGN_CANDIDATE_JOB_K", "500"))
    candidate_pred_job_k = int(os.environ.get("DAT_TGN_CANDIDATE_PRED_JOB_K", "5"))
    candidate_max_k = int(os.environ.get("DAT_TGN_CANDIDATE_MAX_K", "5000"))
    candidate_model_top_k = int(os.environ.get("DAT_TGN_CANDIDATE_MODEL_TOP_K", "0"))
    train_user_limit = int(os.environ.get("DAT_TGN_TRAIN_USER_LIMIT", "0"))
    test_user_limit = int(os.environ.get("DAT_TGN_TEST_USER_LIMIT", "0"))
    loader_workers = int(os.environ.get("DAT_TGN_DATALOADER_WORKERS", "0"))
    pin_memory = torch.cuda.is_available() and os.environ.get("DAT_TGN_PIN_MEMORY", "1") != "0"
    amp_dtype_name = os.environ.get("DAT_TGN_AMP_DTYPE", "float16").strip().lower()
    device = os.environ.get("DAT_TGN_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")
    out_dir = os.environ.get(
        "DAT_TGN_RESULT_DIR",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_tgn_master"),
    )

    torch_dev = torch.device(device if (not str(device).startswith("cuda") or torch.cuda.is_available()) else "cpu")
    if torch_dev.type == "cuda":
        torch.backends.cudnn.benchmark = os.environ.get("DAT_TGN_CUDNN_BENCHMARK", "1") != "0"
        torch.set_float32_matmul_precision(os.environ.get("DAT_TGN_MATMUL_PRECISION", "high"))
    train_until_env = os.environ.get("DAT_TGN_TRAIN_UNTIL", "").strip()
    master_train_until = int(train_until_env) if train_until_env else None
    data = load_dat_tgn_sequences(
        data_dir,
        master_train_until,
        expand_duration,
        company_name_dim if use_company_name else 0,
        job_text_dim if use_job_text else 0,
    )
    if train_user_limit > 0 and len(data["histories"]) > train_user_limit:
        preferred = [uid for uid in data["test_users"] if uid in data["histories"]]
        selected = []
        seen_selected = set()
        for uid in preferred:
            selected.append(uid)
            seen_selected.add(uid)
            if len(selected) >= train_user_limit:
                break
        if len(selected) < train_user_limit:
            for uid in sorted(data["histories"]):
                if uid not in seen_selected:
                    selected.append(uid)
                    seen_selected.add(uid)
                    if len(selected) >= train_user_limit:
                        break
        selected = set(selected)
        data["histories"] = {uid: data["histories"][uid] for uid in selected}
        data["test_users"] = [uid for uid in data["test_users"] if uid in selected]
        print(f"Limited train histories to {len(data['histories'])} users via DAT_TGN_TRAIN_USER_LIMIT.")
    if test_user_limit > 0 and len(data["test_users"]) > test_user_limit:
        data["test_users"] = data["test_users"][:test_user_limit]
        print(f"Limited evaluation users to {len(data['test_users'])} via DAT_TGN_TEST_USER_LIMIT.")
    print(
        f"Loaded data: users={data['user_cnt']} comps={data['comp_cnt']} jobs={data['job_cnt']} "
        f"test_users={len(data['test_users'])} train_until={data['train_until']}"
    )
    print(
        f"Train histories={len(data['histories'])} expanded_duration={data['expand_duration']} "
        f"expanded_events={data['expanded_event_count']}"
    )
    engine_label = (
        "DAT_TGN_MASTER_WITH_STRUCTURED_PRIORS"
        if graph_backbone == "tgn"
        else f"DAT_{graph_backbone.upper()}_BACKBONE_WITH_STRUCTURED_PRIORS"
    )
    print(
        engine_label
        + ("+COMPANY_NAME_COLDSTART" if data.get("company_name_features") is not None else "")
        + f" backbone={graph_backbone}"
    )

    if multi_label_train and not horizon_aware_train:
        print("Multi-label set training requires horizon-aware prefixes; enabling DAT_TGN_HORIZON_AWARE_TRAIN=1.")
        horizon_aware_train = True
    use_field_aux = field_aux_weight > 0 and data.get("field_aux_available", False)
    use_stage_aux = stage_aux_weight > 0 and data.get("stage_aux_available", False)
    use_stage_model = data.get("stage_cnt", 0) > 0 and data.get("job_to_stage") is not None
    if field_aux_weight > 0 and not use_field_aux:
        print("Field auxiliary loss requested but job_aux.pickle is missing or incomplete; continuing without it.")
    if stage_aux_weight > 0 and not use_stage_aux:
        print("Stage auxiliary loss requested but job_aux.pickle is missing stage labels; continuing without it.")
    if multi_label_train:
        dataset = HorizonAwareMultiLabelEventDataset(
            data["histories"],
            data.get("field_histories", {}),
            data.get("stage_histories", {}),
            data.get("label_weight_histories", {}),
            max_len,
            horizon,
        )
        collate_fn = collate_multilabel_events
        print(
            f"Horizon-aware multi-label training enabled: horizon={horizon}, "
            f"fields={data.get('field_cnt', 0)} stages={data.get('stage_cnt', 0)}"
        )
    elif (use_field_aux or use_stage_model) and horizon_aware_train:
        dataset = HorizonAwareEventWithAuxDataset(
            data["histories"],
            data.get("field_histories", {}),
            data.get("stage_histories", {}),
            data.get("label_weight_histories", {}),
            max_len,
            horizon,
        )
        collate_fn = collate_events_with_aux
        print(
            f"Horizon-aware training enabled: horizon={horizon}, fields={data.get('field_cnt', 0)} "
            f"field_weight={field_aux_weight} stages={data.get('stage_cnt', 0)} "
            f"stage_weight={stage_aux_weight}"
        )
    elif use_field_aux or use_stage_model:
        dataset = CareerNextEventWithAuxDataset(
            data["histories"],
            data.get("field_histories", {}),
            data.get("stage_histories", {}),
            data.get("label_weight_histories", {}),
            max_len,
        )
        collate_fn = collate_events_with_aux
        print(
            f"Auxiliary tasks enabled: fields={data.get('field_cnt', 0)} weight={field_aux_weight}, "
            f"stages={data.get('stage_cnt', 0)} weight={stage_aux_weight}"
        )
    elif horizon_aware_train:
        dataset = HorizonAwareEventDataset(data["histories"], max_len, horizon)
        collate_fn = collate_events
        print(f"Horizon-aware training enabled: horizon={horizon}")
    else:
        dataset = CareerNextEventDataset(data["histories"], max_len)
        collate_fn = collate_events
    loader_kwargs = {
        "batch_size": batch_size,
        "shuffle": True,
        "collate_fn": collate_fn,
        "num_workers": loader_workers,
        "pin_memory": pin_memory,
    }
    if loader_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = int(os.environ.get("DAT_TGN_PREFETCH_FACTOR", "2"))
    loader = DataLoader(dataset, **loader_kwargs)
    print(f"Training items={len(dataset)}")
    if len(dataset) == 0:
        raise RuntimeError(
            "No training items were generated. If DAT_TGN_HORIZON_AWARE_TRAIN=1, "
            "check DAT_TGN_HORIZON and the training time span."
        )
    tgn_model = DurationAwareTernaryTGN(
        data["user_cnt"],
        data["comp_cnt"],
        data["job_cnt"],
        emb,
        attn_heads=attn_heads,
        triple_neg=triple_neg,
        dropout=dropout,
        company_name_dim=company_name_dim,
        use_company_name=use_company_name,
        use_graph_attention=use_graph_attention,
        use_structured_logits=use_structured_priors,
        field_cnt=data.get("field_cnt", 0) if use_field_aux else 0,
        stage_cnt=data.get("stage_cnt", 0) if use_stage_model else 0,
        job_text_dim=data.get("job_text_dim", 0) if use_job_text else 0,
        use_job_transition=use_job_transition,
        use_duration_time=use_duration_time,
        use_temporal_attention=use_temporal_attention,
        use_ternary_fusion=use_ternary_fusion,
        contrast_temperature=contrast_temperature,
        graph_backbone=graph_backbone,
        graph_layers=graph_layers,
    ).to(torch_dev)
    if use_frequency_priors:
        tgn_model.set_frequency_priors(data["comp_freq"], data["job_freq"])
    tgn_model.set_company_name_features(data.get("company_name_features"))
    tgn_model.set_job_text_features(data.get("job_text_features"))
    tgn_model.set_job_to_stage(data.get("job_to_stage"))
    tgn_model.set_job_transition_prior(data.get("job_transition_prior"))
    if zero_unseen_company_embedding:
        tgn_model.set_company_seen_mask(data.get("comp_seen_mask"))
    if use_structured_priors or use_graph_attention:
        priors = build_structured_priors(data, prior_topk, user_prior_topk, prior_decay)
        tgn_model.set_structured_priors(priors)
    candidate_config = {
        "enabled": candidate_eval,
        "global_k": candidate_global_k,
        "user_k": candidate_user_k,
        "comp_k": candidate_comp_k,
        "job_k": candidate_job_k,
        "pred_job_k": candidate_pred_job_k,
        "max_candidates": candidate_max_k,
        "model_top_k": candidate_model_top_k,
        "prior_decay": prior_decay,
    }
    candidate_tables = None
    if candidate_eval:
        candidate_tables = build_candidate_tables(
            data,
            candidate_global_k,
            candidate_user_k,
            candidate_comp_k,
            candidate_job_k,
            prior_decay,
        )
        print(
            "Candidate rerank eval enabled: "
            f"global_k={candidate_global_k} user_k={candidate_user_k} comp_k={candidate_comp_k} "
            f"job_k={candidate_job_k} pred_job_k={candidate_pred_job_k} "
            f"model_top_k={candidate_model_top_k} max_k={candidate_max_k}"
        )
    comp_candidate_mask = None
    if mask_unseen_negatives and data.get("comp_seen_mask") is not None:
        comp_candidate_mask = torch.as_tensor(data["comp_seen_mask"], dtype=torch.bool, device=torch_dev)
    job_class_weight = None
    if job_class_balance:
        freq = torch.as_tensor(data["job_freq"], dtype=torch.float32, device=torch_dev)
        seen = freq > 0
        weights = torch.ones_like(freq)
        if bool(seen.any()):
            inv = torch.rsqrt(freq[seen].clamp_min(1.0))
            inv = inv / inv.mean().clamp_min(1e-6)
            weights[seen] = inv
        job_class_weight = weights
    optimizer = torch.optim.Adam(tgn_model.parameters(), lr=lr)
    use_amp = torch_dev.type == "cuda" and os.environ.get("DAT_TGN_AMP", "1") != "0"
    amp_dtype = torch.bfloat16 if amp_dtype_name in {"bf16", "bfloat16"} else torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    os.makedirs(out_dir, exist_ok=True)
    metrics_path = os.path.join(out_dir, "metrics.csv")
    best_path = os.path.join(out_dir, "best_model.pt")
    checkpoint_paths = {
        "avg_mrr": os.path.join(out_dir, "best_avg_model.pt"),
        "balanced_mrr": os.path.join(out_dir, "best_balanced_model.pt"),
        "balanced_changed_mrr": os.path.join(out_dir, "best_balanced_changed_model.pt"),
        "company_mrr": os.path.join(out_dir, "best_company_model.pt"),
        "job_mrr": os.path.join(out_dir, "best_job_model.pt"),
        "job_changed_mrr": os.path.join(out_dir, "best_job_changed_model.pt"),
    }
    checkpoint_best = {name: -1.0 for name in checkpoint_paths}
    best_mrr = -1.0
    config = {
        "engine": engine_label,
        "backbone": graph_backbone,
        "data_dir": data_dir,
        "device": str(torch_dev),
        "epochs": epochs,
        "batch_size": batch_size,
        "emb_dim": emb,
        "max_len": max_len,
        "lr": lr,
        "triple_weight": triple_weight,
        "triple_neg": triple_neg,
        "contrast_temperature": contrast_temperature,
        "attn_heads": attn_heads,
        "user_weight": user_weight,
        "comp_weight": comp_weight,
        "job_weight": job_weight,
        "field_aux_weight": field_aux_weight,
        "field_aux_enabled": use_field_aux,
        "stage_aux_weight": stage_aux_weight,
        "stage_aux_enabled": use_stage_aux,
        "stage_hierarchy_enabled": use_stage_model,
        "use_job_transition": use_job_transition,
        "job_change_weight": job_change_weight,
        "multi_label_train": multi_label_train,
        "global_memory_train": global_memory_train,
        "global_memory_eval": global_memory_eval,
        "global_memory_init": global_memory_init,
        "use_job_text": use_job_text,
        "job_text_dim": data.get("job_text_dim", 0),
        "job_label_smoothing": job_label_smoothing,
        "job_class_balance": job_class_balance,
        "comp_margin_weight": comp_margin_weight,
        "job_margin_weight": job_margin_weight,
        "margin_neg": margin_neg,
        "margin": margin,
        "hard_neg_fraction": hard_neg_fraction,
        "prior_topk": prior_topk,
        "user_prior_topk": user_prior_topk,
        "prior_decay": prior_decay,
        "best_metric_name": best_metric_name,
        "early_stop_patience": early_stop_patience,
        "min_epochs": min_epochs,
        "eval_before_train": eval_before_train,
        "dropout": dropout,
        "horizon": horizon,
        "horizon_aware_train": horizon_aware_train,
        "eval_batch_size": eval_batch_size,
        "expand_duration": expand_duration,
        "use_duration_time": use_duration_time,
        "use_temporal_attention": use_temporal_attention,
        "use_ternary_fusion": use_ternary_fusion,
        "graph_backbone": graph_backbone,
        "graph_layers": graph_layers,
        "use_company_name": use_company_name,
        "company_name_dim": data.get("company_name_dim", 0),
        "has_company_name_features": data.get("company_name_features") is not None,
        "company_feature_mode": data.get("company_feature_mode", "none"),
        "mask_unseen_negatives": mask_unseen_negatives,
        "zero_unseen_company_embedding": zero_unseen_company_embedding,
        "use_frequency_priors": use_frequency_priors,
        "use_structured_priors": use_structured_priors,
        "use_graph_attention": use_graph_attention,
        "candidate_eval": candidate_eval,
        "candidate_global_k": candidate_global_k,
        "candidate_user_k": candidate_user_k,
        "candidate_comp_k": candidate_comp_k,
        "candidate_job_k": candidate_job_k,
        "candidate_pred_job_k": candidate_pred_job_k,
        "candidate_max_k": candidate_max_k,
        "candidate_model_top_k": candidate_model_top_k,
        "requested_train_until": master_train_until,
        "use_amp": use_amp,
        "amp_dtype": str(amp_dtype).replace("torch.", ""),
        "loader_workers": loader_workers,
        "pin_memory": pin_memory,
        "train_user_limit": train_user_limit,
        "test_user_limit": test_user_limit,
        "data_stats": {
            "users": data["user_cnt"],
            "companies": data["comp_cnt"],
            "jobs": data["job_cnt"],
            "fields": data.get("field_cnt", 0),
            "stages": data.get("stage_cnt", 0),
            "test_users": len(data["test_users"]),
            "train_until": data["train_until"],
            "training_items": len(dataset),
            "expanded_event_count": data["expanded_event_count"],
        },
    }
    print("Saved config to", save_run_config(out_dir, config))
    metrics_header = [
        "epoch", "loss", "avg_mrr", "avg_hits1", "avg_hits3", "avg_hits5", "avg_hits10",
        "company_mrr", "company_hits1", "company_hits3", "company_hits5", "company_hits10",
        "company_seen_mrr", "company_seen_hits10",
        "company_unseen_mrr", "company_unseen_hits10",
        "job_mrr", "job_hits1", "job_hits3", "job_hits5", "job_hits10",
        "company_labels", "company_seen_labels", "company_unseen_labels", "job_labels",
        "company_candidate_recall", "company_seen_candidate_recall", "company_unseen_candidate_recall",
        "avg_candidate_count", "median_candidate_count",
        "candidate_avg_mrr", "candidate_company_mrr", "candidate_company_hits10",
        "candidate_company_seen_mrr", "candidate_company_unseen_mrr",
        "field_mrr", "field_hits10", "field_labels",
        "stage_mrr", "stage_hits10", "stage_labels",
        "job_changed_mrr", "job_changed_hits10", "job_changed_labels",
        "job_unchanged_mrr", "job_unchanged_hits10", "job_unchanged_labels",
        "balanced_mrr", "balanced_changed_mrr", "global_memory_eval",
    ]

    def metrics_row(epoch_value, loss_value, metrics):
        return [
            epoch_value, round(loss_value, 6), metrics["avg_mrr"], metrics["avg_hits1"], metrics["avg_hits3"],
            metrics["avg_hits5"], metrics["avg_hits10"],
            metrics["company_mrr"], metrics["company_hits1"], metrics["company_hits3"],
            metrics["company_hits5"], metrics["company_hits10"],
            metrics["company_seen_mrr"], metrics["company_seen_hits10"],
            metrics["company_unseen_mrr"], metrics["company_unseen_hits10"],
            metrics["job_mrr"], metrics["job_hits1"], metrics["job_hits3"],
            metrics["job_hits5"], metrics["job_hits10"], metrics["company_labels"],
            metrics["company_seen_labels"], metrics["company_unseen_labels"], metrics["job_labels"],
            metrics.get("company_candidate_recall", 0.0),
            metrics.get("company_seen_candidate_recall", 0.0),
            metrics.get("company_unseen_candidate_recall", 0.0),
            metrics.get("avg_candidate_count", 0.0),
            metrics.get("median_candidate_count", 0.0),
            metrics.get("candidate_avg_mrr", 0.0),
            metrics.get("candidate_company_mrr", 0.0),
            metrics.get("candidate_company_hits10", 0.0),
            metrics.get("candidate_company_seen_mrr", 0.0),
            metrics.get("candidate_company_unseen_mrr", 0.0),
            metrics.get("field_mrr", 0.0),
            metrics.get("field_hits10", 0.0),
            metrics.get("field_labels", 0),
            metrics.get("stage_mrr", 0.0),
            metrics.get("stage_hits10", 0.0),
            metrics.get("stage_labels", 0),
            metrics.get("job_changed_mrr", 0.0),
            metrics.get("job_changed_hits10", 0.0),
            metrics.get("job_changed_labels", 0),
            metrics.get("job_unchanged_mrr", 0.0),
            metrics.get("job_unchanged_hits10", 0.0),
            metrics.get("job_unchanged_labels", 0),
            metrics.get("balanced_mrr", 0.0),
            metrics.get("balanced_changed_mrr", 0.0),
            int(bool(metrics.get("global_memory_eval", False))),
        ]

    def masked_cross_entropy(logits, target, candidate_mask):
        if candidate_mask is None:
            return torch.nn.functional.cross_entropy(logits, target)
        masked = logits.masked_fill(~candidate_mask.view(1, -1), torch.finfo(logits.dtype).min)
        return torch.nn.functional.cross_entropy(masked, target)

    def save_secondary_checkpoints(metrics):
        for metric_name, path in checkpoint_paths.items():
            score = float(metrics.get(metric_name, 0.0) or 0.0)
            if score > checkpoint_best[metric_name]:
                checkpoint_best[metric_name] = score
                torch.save(tgn_model.state_dict(), path)

    def run_eval():
        if global_memory_eval:
            return evaluate_global_stream(
                tgn_model, data, torch_dev, horizon, eval_batch_size,
                memory_init=global_memory_init,
            )
        return evaluate(
            tgn_model, data, torch_dev, max_len, horizon, eval_batch_size,
            candidate_config=candidate_config, candidate_tables=candidate_tables,
        )

    with open(metrics_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(metrics_header)

    epochs_without_improvement = 0
    if eval_before_train:
        metrics = run_eval()
        best_score = metrics.get(best_metric_name, metrics["avg_mrr"])
        best_mrr = best_score
        print(
            f"epoch=-1 loss=0.0000 avg_mrr={metrics['avg_mrr']:.4f} "
            f"company_mrr={metrics['company_mrr']:.4f} seen={metrics['company_seen_mrr']:.4f} "
            f"unseen={metrics['company_unseen_mrr']:.4f} job_mrr={metrics['job_mrr']:.4f}"
            f" changed_job_mrr={metrics.get('job_changed_mrr', 0.0):.4f}"
            + (f" field_mrr={metrics.get('field_mrr', 0.0):.4f}" if use_field_aux else "")
            + (f" stage_mrr={metrics.get('stage_mrr', 0.0):.4f}" if use_stage_aux else "")
            + (" global_mem=1" if metrics.get("global_memory_eval", False) else "")
            + (
                f" candidate_avg_mrr={metrics.get('candidate_avg_mrr', 0.0):.4f} "
                f"candidate_recall={metrics.get('company_candidate_recall', 0.0):.2f}"
                if candidate_eval else ""
            )
        )
        with open(metrics_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(metrics_row(-1, 0.0, metrics))
        torch.save(tgn_model.state_dict(), best_path)
        save_secondary_checkpoints(metrics)
    else:
        best_score = -1.0

    for epoch in range(epochs):
        if global_memory_train:
            avg_loss, stream_items = train_global_stream_epoch(
                tgn_model,
                data,
                torch_dev,
                optimizer,
                scaler,
                horizon,
                batch_size,
                use_amp,
                amp_dtype,
                comp_candidate_mask=comp_candidate_mask,
                use_field_aux=use_field_aux,
                use_stage_aux=use_stage_aux,
                comp_weight=comp_weight,
                job_weight=job_weight,
                user_weight=user_weight,
                triple_weight=triple_weight,
                field_aux_weight=field_aux_weight,
                stage_aux_weight=stage_aux_weight,
                use_job_transition=use_job_transition,
                job_change_weight=job_change_weight,
                comp_margin_weight=comp_margin_weight,
                job_margin_weight=job_margin_weight,
                margin_neg=margin_neg,
                margin=margin,
                hard_neg_fraction=hard_neg_fraction,
                job_class_weight=job_class_weight,
                job_label_smoothing=job_label_smoothing,
                memory_init=global_memory_init,
            )
            if epoch == 0:
                print(f"Global stream training targets={stream_items}")
        else:
            tgn_model.train()
            total_loss = 0.0
            for batch in tqdm(loader):
                if multi_label_train:
                    (
                        users, comps, jobs, durs, gaps, lengths,
                        target_c, target_j, target_cs, target_js,
                        target_fields, target_stages, label_weight,
                    ) = batch
                    target_field = target_stage = None
                elif use_field_aux or use_stage_model:
                    (
                        users, comps, jobs, durs, gaps, lengths,
                        target_c, target_j, target_field, target_stage, label_weight,
                    ) = batch
                    target_cs = target_js = target_fields = target_stages = None
                else:
                    users, comps, jobs, durs, gaps, lengths, target_c, target_j = batch
                    target_field = target_stage = None
                    target_cs = target_js = target_fields = target_stages = None
                    label_weight = None
                users = users.to(torch_dev)
                comps = comps.to(torch_dev)
                jobs = jobs.to(torch_dev)
                durs = durs.to(torch_dev)
                gaps = gaps.to(torch_dev)
                lengths = lengths.to(torch_dev)
                target_c = target_c.to(torch_dev)
                target_j = target_j.to(torch_dev)
                if target_field is not None:
                    target_field = target_field.to(torch_dev)
                if target_stage is not None:
                    target_stage = target_stage.to(torch_dev)
                if target_cs is not None:
                    target_cs = target_cs.to(torch_dev)
                    target_js = target_js.to(torch_dev)
                    target_fields = target_fields.to(torch_dev)
                    target_stages = target_stages.to(torch_dev)
                if label_weight is not None:
                    label_weight = label_weight.to(torch_dev)

                optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=use_amp, dtype=amp_dtype):
                    return_aux = use_field_aux or use_stage_aux or use_job_transition
                    if return_aux:
                        comp_logits, job_logits, user_logits, dyn_u, aux_logits = tgn_model(
                            users,
                            comps,
                            jobs,
                            durs,
                            gaps,
                            lengths,
                            return_user_logits=user_weight > 0,
                            return_aux_logits=True,
                        )
                    else:
                        comp_logits, job_logits, user_logits, dyn_u = tgn_model(
                            users,
                            comps,
                            jobs,
                            durs,
                            gaps,
                            lengths,
                            return_user_logits=user_weight > 0,
                        )
                        aux_logits = {}
                    if multi_label_train:
                        comp_loss = multi_positive_nll(comp_logits, target_cs, label_weight, candidate_mask=comp_candidate_mask)
                        job_loss = multi_positive_nll(job_logits, target_js, label_weight)
                        target_c = first_positive(target_cs, target_c)
                        target_j = first_positive(target_js, target_j)
                        if use_field_aux and "field_logits" in aux_logits:
                            field_loss = multi_positive_nll(aux_logits["field_logits"], target_fields, label_weight)
                        else:
                            field_loss = torch.zeros((), dtype=comp_logits.dtype, device=torch_dev)
                        if use_stage_aux and "stage_logits" in aux_logits:
                            stage_loss = multi_positive_nll(aux_logits["stage_logits"], target_stages, label_weight)
                        else:
                            stage_loss = torch.zeros((), dtype=comp_logits.dtype, device=torch_dev)
                    else:
                        comp_loss_logits = comp_logits
                        if comp_candidate_mask is not None:
                            comp_loss_logits = comp_logits.masked_fill(
                                ~comp_candidate_mask.view(1, -1), torch.finfo(comp_logits.dtype).min
                            )
                        comp_loss = weighted_cross_entropy(comp_loss_logits, target_c, label_weight)
                        job_loss = weighted_cross_entropy(
                            job_logits, target_j, label_weight,
                            class_weight=job_class_weight,
                            label_smoothing=job_label_smoothing,
                        )
                        if use_field_aux and "field_logits" in aux_logits:
                            field_loss = weighted_cross_entropy(aux_logits["field_logits"], target_field, label_weight)
                        else:
                            field_loss = torch.zeros((), dtype=comp_logits.dtype, device=torch_dev)
                        if use_stage_aux and "stage_logits" in aux_logits:
                            stage_loss = weighted_cross_entropy(aux_logits["stage_logits"], target_stage, label_weight)
                        else:
                            stage_loss = torch.zeros((), dtype=comp_logits.dtype, device=torch_dev)
                    if use_job_transition and "job_change_logits" in aux_logits:
                        last_idx = (lengths.to(torch_dev) - 1).clamp_min(0)
                        last_j = jobs[torch.arange(jobs.size(0), device=torch_dev), last_idx]
                        if multi_label_train and target_js is not None:
                            valid_targets = target_js >= 0
                            changed_target = ((target_js != last_j.view(-1, 1)) & valid_targets).any(dim=1).float()
                        else:
                            changed_target = (target_j != last_j).float()
                        job_change_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                            aux_logits["job_change_logits"].float(),
                            changed_target,
                        )
                    else:
                        job_change_loss = torch.zeros((), dtype=comp_logits.dtype, device=torch_dev)
                    if user_weight > 0 and user_logits is not None:
                        user_loss = torch.nn.functional.cross_entropy(user_logits, users)
                    else:
                        user_loss = torch.zeros((), dtype=comp_logits.dtype, device=torch_dev)
                    triple_loss = tgn_model.triple_contrastive_loss(
                        dyn_u, target_c, target_j, users, comp_candidate_mask=comp_candidate_mask
                    ) if triple_weight > 0 else torch.zeros((), dtype=comp_logits.dtype, device=torch_dev)
                    comp_margin_loss = tgn_model.sampled_margin_loss(
                        comp_logits, target_c, neg_samples=margin_neg, margin=margin,
                        hard_fraction=hard_neg_fraction, candidate_mask=comp_candidate_mask,
                    ) if comp_margin_weight > 0 else torch.zeros((), dtype=comp_logits.dtype, device=torch_dev)
                    job_margin_loss = tgn_model.sampled_margin_loss(
                        job_logits, target_j, neg_samples=margin_neg, margin=margin,
                        hard_fraction=hard_neg_fraction,
                    ) if job_margin_weight > 0 else torch.zeros((), dtype=comp_logits.dtype, device=torch_dev)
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
                torch.nn.utils.clip_grad_norm_(tgn_model.parameters(), 5.0)
                scaler.step(optimizer)
                scaler.update()
                total_loss += float(loss.detach().cpu())

            avg_loss = total_loss / max(len(loader), 1)
        metrics = run_eval()
        print(
            f"epoch={epoch} loss={avg_loss:.4f} avg_mrr={metrics['avg_mrr']:.4f} "
            f"company_mrr={metrics['company_mrr']:.4f} seen={metrics['company_seen_mrr']:.4f} "
            f"unseen={metrics['company_unseen_mrr']:.4f} job_mrr={metrics['job_mrr']:.4f} "
            f"changed_job_mrr={metrics.get('job_changed_mrr', 0.0):.4f} "
            f"c_h1/h5/h10={metrics['company_hits1']:.2f}/{metrics['company_hits5']:.2f}/{metrics['company_hits10']:.2f} "
            f"j_h1/h5/h10={metrics['job_hits1']:.2f}/{metrics['job_hits5']:.2f}/{metrics['job_hits10']:.2f} "
            f"avg_h10={metrics['avg_hits10']:.4f}"
            + (f" field_mrr={metrics.get('field_mrr', 0.0):.4f}" if use_field_aux else "")
            + (f" stage_mrr={metrics.get('stage_mrr', 0.0):.4f}" if use_stage_aux else "")
            + (" global_mem=1" if metrics.get("global_memory_eval", False) else "")
            + (
                f" candidate_avg_mrr={metrics.get('candidate_avg_mrr', 0.0):.4f} "
                f"candidate_recall={metrics.get('company_candidate_recall', 0.0):.2f}"
                if candidate_eval else ""
            )
        )
        with open(metrics_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(metrics_row(epoch, avg_loss, metrics))
        save_secondary_checkpoints(metrics)
        score = metrics.get(best_metric_name, metrics["avg_mrr"])
        if score > best_score:
            best_score = score
            best_mrr = score
            epochs_without_improvement = 0
            torch.save(tgn_model.state_dict(), best_path)
        else:
            epochs_without_improvement += 1
        if epoch + 1 >= min_epochs and early_stop_patience > 0 and epochs_without_improvement >= early_stop_patience:
            print(
                f"Early stopping at epoch {epoch}; best {best_metric_name}={best_score:.6f}."
            )
            break

    print("Training finished. Metrics saved to", metrics_path)
    print("Best model saved to", best_path)
    print(
        "Secondary checkpoints: "
        + ", ".join(
            f"{name}={checkpoint_best[name]:.6f}" for name in sorted(checkpoint_best)
        )
    )


if __name__ == "__main__":
    run()


