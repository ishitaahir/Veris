
"""
ECE750T - Veris Responsible AI Evaluation

Exploratory evaluation of knowledge-based disagreement
for neural network error detection.

The original training split could not be recovered.
Results must not be interpreted as independent validation.
"""

from pathlib import Path
import pickle
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy.optimize import minimize_scalar
from scipy.special import softmax
from scipy.stats import rankdata
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    log_loss
)
from sklearn.linear_model import LogisticRegression

# =========================================================
# 1. CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "symcat" / "data"
OUT = ROOT / "research" / "results"
OUT.mkdir(exist_ok=True)

SEED = 42
N_CASES = 10000
N_CAL = 2000
MC_PASSES = 50
BOOTSTRAPS = 500
BATCH_SIZE = 512

np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(4)

rng = np.random.default_rng(SEED)
start = time.time()

print("Starting Veris research evaluation...", flush=True)

# =========================================================
# 2. ORIGINAL NEURAL NETWORK
# =========================================================

class ImprovedDiseaseModel(nn.Module):
    def __init__(self, num_symptoms, num_diseases):
        super().__init__()
        layers = []
        in_dim = num_symptoms

        for hidden_dim, dropout_rate in zip(
            [1024, 512, 256], [0.4, 0.3, 0.2]
        ):
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout_rate)
            ])
            in_dim = hidden_dim

        layers.append(nn.Linear(in_dim, num_diseases))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


with open(DATA / "symptom_encoder.pkl", "rb") as f:
    symptom_to_idx = pickle.load(f)

with open(DATA / "idx_to_disease.pkl", "rb") as f:
    idx_to_disease = pickle.load(f)

symptoms = sorted(
    symptom_to_idx, key=symptom_to_idx.get
)

diseases = [
    idx_to_disease[i]
    for i in range(len(idx_to_disease))
]

disease_to_idx = {
    d: i for i, d in enumerate(diseases)
}

checkpoint = torch.load(
    ROOT / "symcat/models/symptom_disease_best.pt",
    map_location="cpu"
)

model = ImprovedDiseaseModel(
    len(symptoms), len(diseases)
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Frozen model loaded.", flush=True)

# =========================================================
# 3. DATASET AND EXPLORATORY SPLIT
# =========================================================

df = pd.read_csv(ROOT / "research/patient_cases.csv")

original_n = len(df)
df = df.drop_duplicates().reset_index(drop=True)

frequencies = df["diseases"].value_counts()

sample = df.sample(
    n=N_CASES, random_state=SEED
).reset_index(drop=True)

X = sample[symptoms].to_numpy(dtype=np.float32)
y = sample["diseases"].map(disease_to_idx).to_numpy()

assert np.isin(X, [0, 1]).all()
assert not pd.isna(y).any()

y = y.astype(int)

X_cal, X_test = X[:N_CAL], X[N_CAL:]
y_cal, y_test = y[:N_CAL], y[N_CAL:]

print("Original records:", original_n)
print("Deduplicated records:", len(df))
print("Calibration cases:", len(X_cal))
print("Evaluation cases:", len(X_test), flush=True)

# =========================================================
# 4. INDEPENDENT KNOWLEDGE SCORER
# =========================================================

kb = pd.read_csv(
    DATA / "merged_symptom_disease_data.csv"
)

W = np.zeros(
    (len(diseases), len(symptoms)),
    dtype=np.float32
)

A = np.zeros_like(W)

for row in kb.itertuples(index=False):
    d = str(row.disease).lower().strip()
    s = str(row.symptom).lower().strip()

    if d in disease_to_idx and s in symptom_to_idx:
        i = disease_to_idx[d]
        j = symptom_to_idx[s]

        W[i, j] = max(W[i, j], float(row.weight))
        A[i, j] = 1.0

assert np.isfinite(W).all()
assert (W >= 0).all()

critical = (W > 0.7).astype(np.float32)

known_count = np.maximum(A.sum(axis=1), 1)
weight_total = np.maximum(W.sum(axis=1), 1e-8)
critical_count = critical.sum(axis=1)

# Renormalized knowledge-only weights.
# Original hybrid network probability is excluded.

def knowledge_scores(x):
    matched = x @ A.T

    completeness = matched / known_count

    coverage = matched / np.maximum(
        x.sum(axis=1, keepdims=True), 1
    )

    weighted_support = (x @ W.T) / weight_total

    missing_critical = (
        critical_count - x @ critical.T
    ) / np.maximum(critical_count, 1)

    scores = (
        0.4375 * completeness
        + 0.3125 * coverage
        + 0.1875 * weighted_support
        - 0.0625 * missing_critical
    )

    scores[:, A.sum(axis=1) == 0] = -1

    return scores


print("Independent knowledge scorer ready.", flush=True)

# =========================================================
# 5. NEURAL INFERENCE AND MC DROPOUT
# =========================================================

@torch.inference_mode()
def get_logits(x):
    model.eval()
    outputs = []

    for i in range(0, len(x), BATCH_SIZE):
        batch = torch.from_numpy(
            x[i:i+BATCH_SIZE]
        )
        outputs.append(model(batch).numpy())

    return np.concatenate(outputs)


@torch.inference_mode()
def mc_uncertainty(x):
    model.eval()

    # Activate dropout only.
    # Batch normalization remains in evaluation mode.
    for layer in model.modules():
        if isinstance(layer, nn.Dropout):
            layer.train()

    outputs = []

    for i in range(0, len(x), BATCH_SIZE):
        batch = torch.from_numpy(
            x[i:i+BATCH_SIZE]
        )

        total = np.zeros(
            (len(batch), len(diseases)),
            dtype=np.float32
        )

        for _ in range(MC_PASSES):
            probs = torch.softmax(
                model(batch), dim=1
            ).numpy()

            total += probs

        mean_p = total / MC_PASSES

        entropy = -np.sum(
            mean_p * np.log(mean_p + 1e-12),
            axis=1
        )

        outputs.append(entropy)

    model.eval()

    return np.concatenate(outputs)

# =========================================================
# 6. CALIBRATION
# =========================================================

cal_logits = get_logits(X_cal)

def temperature_loss(t):
    return log_loss(
        y_cal,
        softmax(cal_logits / t, axis=1),
        labels=np.arange(len(diseases))
    )

temperature = minimize_scalar(
    temperature_loss,
    bounds=(0.1, 10),
    method="bounded"
).x

print("Fitted temperature:", temperature, flush=True)

# =========================================================
# 7. ERROR DETECTION SIGNALS
# =========================================================

def get_signals(x, labels, include_mc=True):

    logits = get_logits(x)
    probs = softmax(logits, axis=1)
    calibrated = softmax(
        logits / temperature, axis=1
    )

    pred = probs.argmax(axis=1)
    confidence = probs.max(axis=1)

    errors = (pred != labels).astype(int)

    scores = knowledge_scores(x)
    knowledge_pred = scores.argmax(axis=1)

    row = np.arange(len(x))

    mismatch = (
        pred != knowledge_pred
    ).astype(float)

    gap = (
        scores.max(axis=1) - scores[row, pred]
    )

    signals = {
        "Confidence": 1 - confidence,
        "Temperature scaling": 1 - calibrated.max(axis=1),
        "Binary disagreement": mismatch,
        "Continuous disagreement": gap
    }

    if include_mc:
        signals["MC Dropout"] = mc_uncertainty(x)

    return {
        "errors": errors,
        "pred": pred,
        "knowledge_pred": knowledge_pred,
        "confidence": confidence,
        "calibrated_confidence": calibrated.max(axis=1),
        "signals": signals
    }


cal = get_signals(
    X_cal, y_cal, include_mc=False
)

def combined_features(result):
    return np.column_stack([
        result["signals"]["Confidence"],
        result["signals"]["Continuous disagreement"]
    ])

combiner = LogisticRegression(
    random_state=SEED
)

combiner.fit(
    combined_features(cal),
    cal["errors"]
)

def add_combined(result):
    result["signals"]["Combined"] = (
        combiner.predict_proba(
            combined_features(result)
        )[:, 1]
    )

# =========================================================
# 8. BASELINE EXPERIMENT
# =========================================================

print("Running baseline and 50-pass MC Dropout...",
      flush=True)

result = get_signals(X_test, y_test)
add_combined(result)

errors = result["errors"]
error_rate = errors.mean()

def auc_safe(e, s):
    if len(np.unique(e)) < 2:
        return np.nan
    return roc_auc_score(e, s)

metrics = [{
    "Method": "Random (theoretical)",
    "AUROC": 0.5,
    "AUPRC": error_rate
}]

for name, signal in result["signals"].items():
    metrics.append({
        "Method": name,
        "AUROC": auc_safe(errors, signal),
        "AUPRC": average_precision_score(
            errors, signal
        )
    })

metrics_df = pd.DataFrame(metrics)
metrics_df.to_csv(
    OUT / "main_metrics.csv", index=False
)

print("\nMAIN RESULTS")
print(metrics_df.to_string(index=False))
print("Neural accuracy:", 1 - error_rate, flush=True)

# =========================================================
# 9. PAIRED BOOTSTRAP CONFIDENCE INTERVALS
# =========================================================

bootstrap_rows = []

for name, signal in result["signals"].items():

    auc_values = []
    differences = []

    for _ in range(BOOTSTRAPS):
        idx = rng.integers(
            0, len(errors), len(errors)
        )

        e = errors[idx]

        if len(np.unique(e)) < 2:
            continue

        a = roc_auc_score(e, signal[idx])

        b = roc_auc_score(
            e,
            result["signals"]["Confidence"][idx]
        )

        auc_values.append(a)
        differences.append(a - b)

    bootstrap_rows.append({
        "Method": name,
        "AUROC_CI_low": np.percentile(auc_values, 2.5),
        "AUROC_CI_high": np.percentile(auc_values, 97.5),
        "Delta_vs_confidence": (
            auc_safe(errors, signal)
            - auc_safe(errors, result["signals"]["Confidence"])
        ),
        "Delta_CI_low": np.percentile(differences, 2.5),
        "Delta_CI_high": np.percentile(differences, 97.5)
    })

pd.DataFrame(bootstrap_rows).to_csv(
    OUT / "bootstrap.csv", index=False
)

# =========================================================
# 10. SIMULATED HUMAN REVIEW
# =========================================================

review_rows = []

review_signals = dict(result["signals"])
review_signals["Random"] = rng.random(len(errors))

# Random tie-breaking avoids label-dependent ordering.
tie_break = rng.random(len(errors))

for name, signal in review_signals.items():

    order = np.lexsort((tie_break, -signal))

    for budget in [0.10, 0.20, 0.30]:

        n_review = int(len(errors) * budget)

        reviewed = errors[order[:n_review]]
        remaining = errors[order[n_review:]]

        precision = reviewed.mean()

        review_rows.append({
            "Method": name,
            "Budget": budget,
            "Review_precision": precision,
            "Errors_captured": (
                reviewed.sum() / max(errors.sum(), 1)
            ),
            "Unreviewed_error_rate": remaining.mean(),
            "Precision_lift": precision / max(error_rate, 1e-8)
        })

review_df = pd.DataFrame(review_rows)
review_df.to_csv(
    OUT / "review_budgets.csv", index=False
)

# =========================================================
# 11. COMPLEMENTARITY AND FALSE ALARMS
# =========================================================

nn_correct = result["pred"] == y_test
kb_correct = result["knowledge_pred"] == y_test

high_conf_error = (
    (result["confidence"] >= 0.90)
    & (~nn_correct)
)

disagreement = (
    result["pred"] != result["knowledge_pred"]
)

def ece(confidence, correct, bins=15):
    total = 0.0

    for i in range(bins):
        lo = i / bins
        hi = (i + 1) / bins

        mask = (
            (confidence >= lo)
            & (
                (confidence <= hi)
                if i == bins - 1
                else (confidence < hi)
            )
        )

        if mask.any():
            total += mask.mean() * abs(
                confidence[mask].mean()
                - correct[mask].mean()
            )

    return float(total)

summary = {
    "original_records": original_n,
    "unique_records": len(df),
    "calibration_cases": len(X_cal),
    "evaluation_cases": len(X_test),
    "checkpoint_epoch": int(checkpoint["epoch"]),
    "checkpoint_validation_accuracy": float(
        checkpoint["val_top1_acc"]
    ),
    "temperature": float(temperature),
    "neural_accuracy": float(nn_correct.mean()),
    "knowledge_accuracy": float(kb_correct.mean()),
    "error_rate": float(error_rate),
    "both_correct": int((nn_correct & kb_correct).sum()),
    "neural_wrong_knowledge_correct": int(
        ((~nn_correct) & kb_correct).sum()
    ),
    "neural_correct_knowledge_wrong": int(
        (nn_correct & (~kb_correct)).sum()
    ),
    "both_wrong": int(
        ((~nn_correct) & (~kb_correct)).sum()
    ),
    "high_confidence_errors": int(high_conf_error.sum()),
    "high_confidence_errors_flagged": int(
        (high_conf_error & disagreement).sum()
    ),
    "correct_predictions_flagged": int(
        (nn_correct & disagreement).sum()
    ),
    "ECE_before": ece(
        result["confidence"], nn_correct
    ),
    "ECE_after": ece(
        result["calibrated_confidence"], nn_correct
    ),
    "evaluation_status": "Exploratory; original split unverified"
}

with open(OUT / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

# =========================================================
# 12. DISEASE FREQUENCY AND SYMPTOM COUNT
# =========================================================

case_frequency = np.array([
    frequencies[diseases[i]] for i in y_test
])

frequency_cutoff = frequencies.median()
symptom_count = X_test.sum(axis=1)
symptom_cutoff = np.median(symptom_count)

groups = {
    "Rare diseases": case_frequency <= frequency_cutoff,
    "Common diseases": case_frequency > frequency_cutoff,
    "Fewer symptoms": symptom_count <= symptom_cutoff,
    "More symptoms": symptom_count > symptom_cutoff
}

subgroup_rows = []

for group, mask in groups.items():

    if mask.sum() == 0:
        continue

    for name, signal in result["signals"].items():
        subgroup_rows.append({
            "Group": group,
            "Cases": int(mask.sum()),
            "Error_rate": errors[mask].mean(),
            "Method": name,
            "AUROC": auc_safe(
                errors[mask], signal[mask]
            )
        })

pd.DataFrame(subgroup_rows).to_csv(
    OUT / "subgroups.csv", index=False
)

# =========================================================
# 13. MISSING SYMPTOM STRESS TEST
# =========================================================

robustness_rows = []

# Nested random masks shared across both mechanisms.
mask_random = rng.random(X_test.shape)

for missing in [0, 0.10, 0.20, 0.30, 0.40]:

    print(
        f"Missing symptom experiment: {missing:.0%}",
        flush=True
    )

    if missing == 0:
        current = result
    else:
        masked = X_test.copy()
        masked[mask_random < missing] = 0

        current = get_signals(masked, y_test)
        add_combined(current)

    e = current["errors"]

    for name, signal in current["signals"].items():

        values = []

        for _ in range(200):
            idx = rng.integers(0, len(e), len(e))

            if len(np.unique(e[idx])) > 1:
                values.append(
                    roc_auc_score(e[idx], signal[idx])
                )

        robustness_rows.append({
            "Missing_fraction": missing,
            "Method": name,
            "AUROC": auc_safe(e, signal),
            "CI_low": np.percentile(values, 2.5)
                if values else np.nan,
            "CI_high": np.percentile(values, 97.5)
                if values else np.nan,
            "Neural_accuracy": 1 - e.mean()
        })

    pd.DataFrame(robustness_rows).to_csv(
        OUT / "missing_symptoms.csv", index=False
    )

robustness_df = pd.DataFrame(robustness_rows)

# =========================================================
# 14. SAVE CASE-LEVEL RESULTS
# =========================================================

case_results = pd.DataFrame({
    "True_class": y_test,
    "Neural_prediction": result["pred"],
    "Knowledge_prediction": result["knowledge_pred"],
    "Error": errors,
    "Confidence": result["confidence"]
})

for name, signal in result["signals"].items():
    case_results[name + "_risk"] = signal

case_results.to_csv(
    OUT / "case_results.csv", index=False
)

# =========================================================
# 15. REPORT FIGURES
# =========================================================

plt.figure(figsize=(8, 4))

ordered = metrics_df.sort_values("AUROC")

plt.barh(ordered["Method"], ordered["AUROC"])
plt.axvline(0.5, linestyle="--", color="gray")
plt.xlim(0, 1)
plt.xlabel("Error-detection AUROC")
plt.tight_layout()

plt.savefig(
    OUT / "main_auroc.pdf", bbox_inches="tight"
)
plt.savefig(
    OUT / "main_auroc.png", dpi=200,
    bbox_inches="tight"
)
plt.close()

plt.figure(figsize=(7, 4))

for name, group in robustness_df.groupby("Method"):
    plt.plot(
        group["Missing_fraction"] * 100,
        group["AUROC"],
        marker="o",
        label=name
    )

plt.axhline(0.5, linestyle="--", color="gray")
plt.xlabel("Symptom removal probability (%)")
plt.ylabel("Error-detection AUROC")
plt.legend(fontsize=7)
plt.tight_layout()

plt.savefig(
    OUT / "missing_symptoms.pdf",
    bbox_inches="tight"
)
plt.savefig(
    OUT / "missing_symptoms.png",
    dpi=200, bbox_inches="tight"
)
plt.close()

plt.figure(figsize=(7, 4))

for name, group in review_df.groupby("Method"):
    plt.plot(
        group["Budget"] * 100,
        group["Errors_captured"] * 100,
        marker="o",
        label=name
    )

plt.xlabel("Review budget (%)")
plt.ylabel("Errors captured (%)")
plt.legend(fontsize=7)
plt.tight_layout()

plt.savefig(
    OUT / "review_budget.pdf",
    bbox_inches="tight"
)
plt.savefig(
    OUT / "review_budget.png",
    dpi=200, bbox_inches="tight"
)
plt.close()

# =========================================================
# 16. FINAL OUTPUT
# =========================================================

summary["runtime_seconds"] = time.time() - start

with open(OUT / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\nFINAL SUMMARY")
print(json.dumps(summary, indent=2))

print("\n20% REVIEW BUDGET")
print(
    review_df[review_df["Budget"] == 0.20]
    .to_string(index=False)
)

print("\nALL EXPERIMENTS COMPLETED")
print("Results saved to:", OUT)
