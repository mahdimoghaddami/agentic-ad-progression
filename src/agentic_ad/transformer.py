"""Temporal/Longitudinal Transformer baseline for next-diagnosis prediction."""
from datetime import date
import math
import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .contracts import CLASSES
from .engine import batches


def _days(a, b):
    return (date.fromisoformat(b) - date.fromisoformat(a)).days


def build_episode_sequences(events, episodes, branches, max_len=24):
    """Build strictly past-only chronological visit sequences for each episode."""
    modalities = [b.modality for b in branches]
    branch_map = {b.modality: b for b in branches}
    ep_by_patient = {}
    for ep in episodes:
        ep_by_patient.setdefault(ep.patient, []).append(ep)

    ev_by_patient = {}
    for e in events:
        if e.patient in ep_by_patient:
            ev_by_patient.setdefault(e.patient, []).append(e)

    sequences = {}
    for patient, eps in ep_by_patient.items():
        current_vals = {}
        last_mod_day = {}
        latest_dx = None
        steps = []
        for _, day, batch in batches(ev_by_patient.get(patient, [])):
            # Only emit sequence steps when a diagnosis or an enabled modality arrives.
            if not any(e.kind == "diagnosis" or e.modality in branch_map for e in batch):
                continue
            obs_mods = set()
            for e in batch:
                if e.kind == "diagnosis":
                    latest_dx = e.values["diagnosis"]
                elif e.modality in branch_map:
                    obs_mods.add(e.modality)
                    last_mod_day[e.modality] = day
                    for k, v in branch_map[e.modality].values_of(e).items():
                        if type(v) in (int, float) and math.isfinite(v):
                            current_vals[f"{e.modality}.{k}"] = float(v)
            steps.append({
                "day": day,
                "values": dict(current_vals),
                "dx": latest_dx,
                "has_mod": {m: float(m in obs_mods) for m in modalities},
                "ever_mod": {m: float(m in last_mod_day) for m in modalities},
                "mod_ages": {
                    m: (_days(last_mod_day[m], day) / 365.25 if m in last_mod_day else 0.0)
                    for m in modalities
                },
            })

        for ep in eps:
            seq_steps = [s for s in steps if s["day"] <= ep.forecast_day][-max_len:]
            if not seq_steps:
                raise ValueError(f"Empty causal sequence for {ep.patient} at {ep.forecast_day}")
            enriched = []
            prev_day = seq_steps[0]["day"]
            for s in seq_steps:
                dt_forecast = max(0, _days(s["day"], ep.forecast_day)) / 365.25
                dt_prev = max(0, _days(prev_day, s["day"])) / 365.25
                enriched.append({
                    **s,
                    "time_feats": [
                        dt_forecast,
                        dt_prev,
                        math.log1p(dt_forecast * 12.0),
                        math.log1p(dt_prev * 12.0),
                    ],
                })
                prev_day = s["day"]
            sequences[(ep.patient, ep.forecast_day, ep.outcome_day)] = enriched
    return sequences


class SequenceEncoder:
    """Fits training-split-only feature vocabulary and standardization."""

    def __init__(self, modalities):
        self.modalities = list(modalities)
        self.keys = []
        self.mean = None
        self.std = None

    def fit(self, train_sequences):
        stats = {}
        for seq in train_sequences:
            for step in seq:
                for k, v in step["values"].items():
                    stats.setdefault(k, []).append(v)
        self.keys = sorted(k for k, vals in stats.items() if len(vals) >= 5 and np.std(vals) > 1e-9)
        self.mean = np.array([float(np.mean(stats[k])) for k in self.keys], dtype=np.float32)
        self.std = np.array([float(np.std(stats[k])) for k in self.keys], dtype=np.float32)
        return self

    @property
    def step_dim(self):
        # numeric features + missingness indicators + has_mod + ever_mod + mod_ages + dx_onehot(4)
        return len(self.keys) * 2 + len(self.modalities) * 3 + 4

    def encode_sequence(self, seq):
        n_keys = len(self.keys)
        key_idx = {k: i for i, k in enumerate(self.keys)}
        steps_x = []
        steps_t = []
        for step in seq:
            vals = np.zeros(n_keys, dtype=np.float32)
            present = np.zeros(n_keys, dtype=np.float32)
            for k, v in step["values"].items():
                idx = key_idx.get(k)
                if idx is not None:
                    vals[idx] = np.clip((v - self.mean[idx]) / max(self.std[idx], 1e-6), -5.0, 5.0)
                    present[idx] = 1.0
            meta = (
                [step["has_mod"][m] for m in self.modalities]
                + [step["ever_mod"][m] for m in self.modalities]
                + [min(step["mod_ages"][m], 10.0) for m in self.modalities]
                + [1.0 if step["dx"] == c else 0.0 for c in CLASSES]
                + [1.0 if step["dx"] is None else 0.0]
            )
            steps_x.append(np.concatenate([vals, present, np.asarray(meta, dtype=np.float32)]))
            steps_t.append(np.asarray(step["time_feats"], dtype=np.float32))
        return np.stack(steps_x), np.stack(steps_t)


class _SeqDataset(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def _collate(batch):
    max_t = max(x.shape[0] for x, _, _ in batch)
    dim = batch[0][0].shape[1]
    bx = torch.zeros(len(batch), max_t, dim, dtype=torch.float32)
    bt = torch.zeros(len(batch), max_t, 4, dtype=torch.float32)
    mask = torch.ones(len(batch), max_t, dtype=torch.bool)
    lengths = torch.zeros(len(batch), dtype=torch.long)
    labels = torch.zeros(len(batch), dtype=torch.long)
    for i, (x, t, y) in enumerate(batch):
        length = x.shape[0]
        bx[i, :length] = torch.from_numpy(x)
        bt[i, :length] = torch.from_numpy(t)
        mask[i, :length] = False
        lengths[i] = length
        labels[i] = y
    return bx, bt, mask, lengths, labels


class LongitudinalTransformer(nn.Module):
    def __init__(self, in_dim, d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.25):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.time_proj = nn.Sequential(
            nn.Linear(4, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, len(CLASSES)),
        )

    def forward(self, x, t, pad_mask, lengths):
        h = self.input_proj(x) + self.time_proj(t)
        seq_len = h.size(1)
        causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=h.device, dtype=torch.bool), diagonal=1)
        enc = self.encoder(h, mask=causal_mask, src_key_padding_mask=pad_mask)
        idx = (lengths - 1).view(-1, 1, 1).expand(-1, 1, enc.size(-1))
        last = enc.gather(1, idx).squeeze(1)
        return self.head(last)


def _predict_logits(model, encoded_items, device, batch_size=64):
    model.eval()
    loader = DataLoader(_SeqDataset(encoded_items), batch_size=batch_size, shuffle=False, collate_fn=_collate)
    logits = []
    with torch.no_grad():
        for bx, bt, mask, lengths, _ in loader:
            out = model(bx.to(device), bt.to(device), mask.to(device), lengths.to(device))
            logits.append(out.cpu().numpy())
    return np.concatenate(logits, axis=0)


def _softmax_with_temp(logits, temperature):
    scaled = logits / temperature
    scaled -= scaled.max(axis=1, keepdims=True)
    probs = np.exp(scaled)
    probs /= probs.sum(axis=1, keepdims=True)
    return probs


def train_and_evaluate_transformer(
    episodes,
    sequences,
    split,
    modalities,
    epochs=80,
    batch_size=32,
    lr=1e-3,
    weight_decay=1e-2,
    seed=77,
    device=None,
):
    """Train on split['train'], calibrate/early-stop on split['validation'], evaluate on split['test']."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    owners = {p: name for name, group in split.items() for p in group}
    by_split = {name: [] for name in ("train", "validation", "test")}
    for ep in episodes:
        name = owners.get(ep.patient)
        if name:
            by_split[name].append(ep)

    encoder = SequenceEncoder(modalities).fit(
        [sequences[(ep.patient, ep.forecast_day, ep.outcome_day)] for ep in by_split["train"]]
    )

    def encode_split(eps):
        return [
            (*encoder.encode_sequence(sequences[(ep.patient, ep.forecast_day, ep.outcome_day)]), CLASSES.index(ep.outcome))
            for ep in eps
        ]

    encoded = {name: encode_split(eps) for name, eps in by_split.items()}
    model = LongitudinalTransformer(in_dim=encoder.step_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    train_loader = DataLoader(_SeqDataset(encoded["train"]), batch_size=batch_size, shuffle=True, collate_fn=_collate)
    val_y = np.array([y for _, _, y in encoded["validation"]], dtype=np.int64)

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        model.train()
        for bx, bt, mask, lengths, labels in train_loader:
            optimizer.zero_grad()
            logits = model(bx.to(device), bt.to(device), mask.to(device), lengths.to(device))
            loss = criterion(logits, labels.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        val_logits = _predict_logits(model, encoded["validation"], device)
        val_probs = _softmax_with_temp(val_logits, 1.0)
        val_loss = float(-np.log(np.maximum(val_probs[np.arange(len(val_y)), val_y], 1e-12)).mean())
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    val_logits = _predict_logits(model, encoded["validation"], device)

    def cal_loss(temp):
        probs = _softmax_with_temp(val_logits, temp)
        return float(-np.log(np.maximum(probs[np.arange(len(val_y)), val_y], 1e-12)).mean())

    temperature = float(min(np.geomspace(0.25, 4.0, 81), key=cal_loss))
    test_logits = _predict_logits(model, encoded["test"], device)
    test_probs = _softmax_with_temp(test_logits, temperature).tolist()

    return {
        "model": model,
        "encoder": encoder,
        "test_episodes": by_split["test"],
        "test_probabilities": test_probs,
        "metadata": {
            "device": str(device),
            "step_dim": encoder.step_dim,
            "n_numeric_features": len(encoder.keys),
            "best_epoch": best_epoch,
            "best_val_log_loss_uncalibrated": best_loss,
            "temperature": temperature,
            "counts": {k: len(v) for k, v in by_split.items()},
        },
    }
