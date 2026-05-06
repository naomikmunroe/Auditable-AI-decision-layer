"""
audit.py
Loads trained model, runs MC Dropout uncertainty quantification,
computes SHAP attributions, applies decision wrapper, and writes audit_data.json.

Run after train.py:
    python train.py
    python audit.py
"""

import re
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import shap
import pickle
import json

FEATURE_NAMES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
]
RANDOM_SEED = 42
MC_PASSES = 30
DROPOUT_P = 0.3

# Decision thresholds — adjust to match domain requirements
UNCERTAINTY_THRESHOLD = 0.12   # σ above this → ESCALATE
CONFIDENCE_LOWER = 0.35        # probability below this → CLEAR
CONFIDENCE_UPPER = 0.65        # probability above this → RECOMMEND
AUDIT_SAMPLE = 20              # number of test records to audit


class DiabetesNet(nn.Module):
    def __init__(self, dropout_p=DROPOUT_P):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(8, 32), nn.ReLU(), nn.Dropout(dropout_p),
            nn.Linear(32, 16), nn.ReLU(), nn.Dropout(dropout_p),
            nn.Linear(16, 1), nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def mc_uncertainty(model, x_tensor, n_passes=MC_PASSES):
    model.train()
    with torch.no_grad():
        passes = torch.stack([model(x_tensor) for _ in range(n_passes)])
    model.eval()
    return passes.mean(0).numpy(), passes.std(0).numpy()


def decision_wrapper(prob, uncertainty):
    """
    Routes model output to a decision category.
    Uncertainty takes precedence over confidence threshold.
    """
    if uncertainty > UNCERTAINTY_THRESHOLD:
        return "ESCALATE", "High variance across MC passes"
    if CONFIDENCE_LOWER < prob < CONFIDENCE_UPPER:
        return "ESCALATE", "Low confidence prediction"
    if prob >= CONFIDENCE_UPPER:
        return "RECOMMEND", "High confidence positive risk"
    return "CLEAR", "High confidence low risk"


def update_dashboard(output, dashboard_path="dashboard.html"):
    try:
        with open(dashboard_path, "r", encoding="utf-8") as f:
            html = f.read()
    except FileNotFoundError:
        print(f"  {dashboard_path} not found — skipping dashboard update")
        return

    blob = json.dumps(output, separators=(",", ":"))
    updated = re.sub(
        r"^const DATA = .*;\s*$",
        f"const DATA = {blob};",
        html,
        count=1,
        flags=re.MULTILINE,
    )

    if updated == html:
        print(f"  Warning: DATA marker not found in {dashboard_path}, skipping update")
        return

    with open(dashboard_path, "w", encoding="utf-8") as f:
        f.write(updated)

    print(f"  {dashboard_path} data blob updated")


def run_audit(data_path="diabetes.csv", model_path="model.pt", scaler_path="scaler.pkl"):
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    df = pd.read_csv(data_path)
    X = df.drop("Outcome", axis=1).values.astype(np.float32)
    y = df["Outcome"].values.astype(np.float32)

    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)

    X_scaled = scaler.transform(X).astype(np.float32)
    X_train, X_test, _, _ = train_test_split(
        X_scaled, y, test_size=0.2, random_state=RANDOM_SEED
    )

    model = DiabetesNet()
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()

    X_te = torch.tensor(X_test)
    mc_mean, mc_std = mc_uncertainty(model, X_te)

    # SHAP — background sample from training set
    def predict_fn(x):
        model.eval()
        with torch.no_grad():
            return model(torch.tensor(x.astype(np.float32))).numpy()

    print("Computing SHAP values...")
    explainer = shap.Explainer(predict_fn, X_train[:50])
    shap_vals = explainer(X_test[:AUDIT_SAMPLE])

    records = []
    for i in range(AUDIT_SAMPLE):
        prob = float(mc_mean[i])
        unc = float(mc_std[i])
        dec, reason = decision_wrapper(prob, unc)
        sv = shap_vals[i].values.tolist()
        top_feature_idx = int(np.argmax(np.abs(sv)))

        original_features = {
            fn: round(float(X_test[i][j] * scaler.scale_[j] + scaler.mean_[j]), 1)
            for j, fn in enumerate(FEATURE_NAMES)
        }

        records.append({
            "id": i + 1,
            "features": original_features,
            "probability": round(prob, 3),
            "uncertainty": round(unc, 4),
            "decision": dec,
            "reason": reason,
            "top_feature": FEATURE_NAMES[top_feature_idx],
            "shap_values": {
                fn: round(float(sv[j]), 4)
                for j, fn in enumerate(FEATURE_NAMES)
            }
        })

    decisions = [r["decision"] for r in records]
    stats = {
        "total": len(records),
        "recommend": decisions.count("RECOMMEND"),
        "escalate": decisions.count("ESCALATE"),
        "clear": decisions.count("CLEAR"),
        "avg_uncertainty": round(float(mc_std[:AUDIT_SAMPLE].mean()), 4),
        "thresholds": {
            "uncertainty": UNCERTAINTY_THRESHOLD,
            "confidence_lower": CONFIDENCE_LOWER,
            "confidence_upper": CONFIDENCE_UPPER,
            "mc_passes": MC_PASSES
        }
    }

    output = {
        "records": records,
        "stats": stats,
        "feature_names": FEATURE_NAMES
    }

    with open("audit_data.json", "w") as f:
        json.dump(output, f, indent=2)

    update_dashboard(output)

    print(f"\nAudit complete. {len(records)} records written to audit_data.json")
    print(f"  RECOMMEND: {stats['recommend']}  ESCALATE: {stats['escalate']}  CLEAR: {stats['clear']}")
    print(f"  Avg uncertainty (σ): {stats['avg_uncertainty']}")


if __name__ == "__main__":
    run_audit()
