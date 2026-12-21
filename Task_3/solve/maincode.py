from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed, parallel_config
from sklearn.metrics import f1_score, log_loss
from sklearn.model_selection import StratifiedKFold
from torch import nn



N_JOBS = 3
N_FOLDS = 8
BATCH_SIZE = 512
FOLD_SEED = 137
MODEL_SEED = 502
FULL_SEEDS = [42, 137, 311, 733]
torch.set_num_threads(1)


data_dir = next(
    folder for folder in (Path("data"), Path("../data"))
    if all((folder / name).is_file() for name in ("train.tsv", "test.tsv"))
)

train = pd.read_csv(data_dir / "train.tsv", sep="\t", keep_default_na=False)
test = pd.read_csv(data_dir / "test.tsv", sep="\t", keep_default_na=False)


roots = """
they again these this before cons a being rel bro time rem b only and
differ dec use their z
""".split()

fragments = """
hn ific ick in urn ne iz iel or ial other art ility ation ate al oc
ural ative ic olog ia rans b l le on it ent ult ull ut ible ations
""".split()

alphabet = [" " + root for root in roots] + fragments
tokens = sorted(alphabet, key=len, reverse=True)


def tokenize(text):
    @lru_cache(maxsize=None)
    def split_from(start):
        if start == len(text):
            return ()
        for token in tokens:
            if text.startswith(token, start):
                suffix = split_from(start + len(token))
                if suffix is not None:
                    return (token,) + suffix
        return None

    result = split_from(0)
    return result


train_tokens = train["text"].map(tokenize)
test_tokens = test["text"].map(tokenize)



def count_tokens(rows):
    frame = pd.DataFrame.from_records([Counter(row) for row in rows], columns=alphabet)
    return frame.fillna(0).to_numpy(dtype=np.float64)


n = len(train)
counts = count_tokens(pd.concat([train_tokens, test_tokens], ignore_index=True))
known = counts[:n].sum(axis=0) > 0
vocab = np.array(alphabet)[known]
X = counts[:, known]
y = train["class"].eq("head").to_numpy(dtype=int)


def centered_pairs(rows):
    pairs = rows.T @ rows - np.diag(rows.sum(axis=0))
    pairs /= pairs.sum()
    marginal = pairs.sum(axis=0)
    return pairs - np.outer(marginal, marginal)


def initial_angles(rows, labels):
    delta = centered_pairs(rows[labels == 1]) - centered_pairs(rows[labels == 0])
    weights = np.sqrt(np.maximum(rows.sum(axis=0) / rows.sum(), 0.001))
    _, axes = np.linalg.eigh(delta / np.outer(weights, weights))
    z = axes[:, -1] + 1j * axes[:, -2]
    anchor = z[vocab == " they"]
    z *= np.conj(anchor) / np.abs(anchor)
    if z[vocab == "ific"].imag.item() < 0:
        z = np.conj(z)
    return np.angle(z)


configs = [
    dict(mode="gate", directions=24, harmonics=2),
    dict(mode="lse", directions=24, harmonics=2),
    dict(mode="lse", directions=48, harmonics=3),
    dict(mode="gate", directions=48, harmonics=2)
]


class AngularModel(nn.Module):
    def __init__(self, angles, mode, directions, harmonics):
        super().__init__()
        self.mode = mode
        self.angle = nn.Parameter(torch.tensor(angles, dtype=torch.float32))
        self.register_buffer("grid", torch.arange(directions) * (np.pi * 2 / directions))
        self.register_buffer("harmonics", torch.arange(1, harmonics + 1).float())
        self.embedding = nn.Parameter(torch.randn(len(angles), 2) * 0.15)
        self.kernel = nn.Sequential(nn.Linear(2 + harmonics, 32), nn.SiLU(), nn.Linear(32, 8))
        self.readout = nn.Sequential(nn.Linear(8, 24), nn.SiLU(), nn.Linear(24, 2))

    def forward(self, counts):
        delta = (self.angle[:, None, None] - self.grid[None, :, None]) * self.harmonics
        features = self.embedding[:, None, :].expand(-1, len(self.grid), -1)
        responses = self.kernel(torch.cat([delta.cos(), features], dim=2))
        pooled = counts.pow(0.5) @ responses.flatten(1)
        sectors = pooled.reshape(len(counts), len(self.grid), -1)
        first, second = self.readout(sectors).unbind(-1)
        if self.mode == "gate":
            return (first.softmax(1) * second).sum(1)
        return first.logsumexp(1) - second.logsumexp(1)


def fit_model(X, y, fit, valid, config, seed, epochs):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = AngularModel(initial_angles(X[fit], y[fit]), **config)
    torch.manual_seed(seed)
    data = torch.tensor(X, dtype=torch.float32)
    target = torch.tensor(y, dtype=torch.float32)
    indices = torch.tensor(fit)
    predict_idx = np.r_[valid, len(y):len(X)]
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.014, weight_decay=0.015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.014 * 0.04)
    criterion = nn.BCEWithLogitsLoss()
    forecasts = []

    for epoch in range(1, epochs + 1):
        model.train()
        order = indices[torch.randperm(len(indices))]
        for batch in order.split(BATCH_SIZE):
            optimizer.zero_grad()
            loss = criterion(model(data[batch]), target[batch])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        schedule.step()

        if epoch in (epochs - 20, epochs - 10, epochs):
            model.eval()
            with torch.no_grad():
                forecasts.append(torch.cat([
                    model(b).sigmoid() for b in data[predict_idx].split(2048)
                ]).numpy())

    proba = np.mean(forecasts, axis=0)
    return proba[:len(valid)], proba[len(valid):]


def macro_f1(target, prob):
    return 100 * f1_score(target, prob >= 0.5, average="macro")


cv = StratifiedKFold(N_FOLDS, shuffle=True, random_state=FOLD_SEED)
folds = list(cv.split(X[:n], y))
jobs = [(k, j, fit, valid) for k in range(2) for j, (fit, valid) in enumerate(folds)]
with parallel_config(backend="loky", inner_max_num_threads=1):
    results = Parallel(n_jobs=N_JOBS, verbose=0)(
        delayed(fit_model)(X, y, fit, valid, configs[k], MODEL_SEED + j, 90)
        for k, j, fit, valid in jobs
    )

oof = np.zeros((2, n))
cv_test = np.zeros((2, len(test)))
for (k, j, fit, valid), (p, q) in zip(jobs, results):
    oof[k, valid] = p
    cv_test[k] += q / N_FOLDS

cv_prob = oof.mean(axis=0)
cv_test_prob = cv_test.mean(axis=0)


full_jobs = [(k, seed) for k in range(len(configs)) for seed in FULL_SEEDS]
with parallel_config(backend="loky", inner_max_num_threads=1):
    full_results = Parallel(n_jobs=N_JOBS, verbose=0)(
        delayed(fit_model)(X, y, np.arange(n), np.array([], dtype=int), configs[k], seed, 100)
        for k, seed in full_jobs
    )

full_test_prob = np.mean([q for _, q in full_results], axis=0)


base_jobs = []
for split_seed, model_seed in [(42, 42), (137, 311)]:
    splitter = StratifiedKFold(4, shuffle=True, random_state=split_seed)
    for j, (fit, valid) in enumerate(splitter.split(X[:n], y)):
        for k in range(2):
            base_jobs.append((split_seed, k, j, fit, valid, model_seed + j))

with parallel_config(backend="loky", inner_max_num_threads=1):
    base_results = Parallel(n_jobs=N_JOBS, verbose=0)(
        delayed(fit_model)(X, y, fit, valid, configs[k], seed, 80)
        for split_seed, k, j, fit, valid, seed in base_jobs
    )

base_oof = np.zeros(n)
base_test_prob = np.zeros(len(test))
for (_, k, j, fit, valid, seed), (p, q) in zip(base_jobs, base_results):
    base_oof[valid] += p / 4
    base_test_prob += q / len(base_results)


comparison_oof = 0.75 * base_oof + 0.25 * cv_prob
evaluation = pd.DataFrame({
    "V3": [macro_f1(y, base_oof), log_loss(y, base_oof)],
    "8 фолдов": [macro_f1(y, cv_prob), log_loss(y, cv_prob)],
    "V3 75% + 8 фолдов 25%": [macro_f1(y, comparison_oof), log_loss(y, comparison_oof)]
}, index=["Macro F1 × 100", "Log loss"]).T


prob = 0.5 * base_test_prob + 0.25 * cv_test_prob + 0.25 * full_test_prob
submission = pd.DataFrame({"class": np.where(prob >= 0.5, "head", "tail")})
submission.to_csv("submission_v4.csv", index=False)
