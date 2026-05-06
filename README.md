# Auditable AI Decision Layer

A prototype demonstrating how transparency and uncertainty quantification can be built into an AI decision pipeline — not as an afterthought, but as structural components.

Built as a deliberate skills project to explore ML-based decision systems where model behaviour is observable, traceable, and escalatable by design.

---

## What it does

The system takes tabular patient data and produces not just a prediction, but a full decision trace: probability estimate, uncertainty score, feature attribution, and a structured audit log entry per record.

Every output is one of three decisions:

- **RECOMMEND** — high confidence positive risk signal
- **ESCALATE** — high uncertainty or low confidence; flagged for human review
- **CLEAR** — high confidence low risk

The point is not the classifier. The point is the layer around it.

---

## Architecture

```
Input data
    │
    ▼
┌─────────────────────────────┐
│  Layer 1: PyTorch MLP       │  Trained classifier
│  8 features → binary output │  Outputs softmax probability
└────────────┬────────────────┘
             │
    ▼
┌─────────────────────────────┐
│  Layer 2: Audit layer       │  MC Dropout (30 passes)
│  Uncertainty quantification │  Flags high variance, low confidence
└────────────┬────────────────┘
             │
    ▼
┌─────────────────────────────┐
│  Layer 3: Decision wrapper  │  Rules-based routing
│  RECOMMEND / ESCALATE / CLEAR│  Based on probability + uncertainty σ
└────────────┬────────────────┘
             │
    ▼
┌─────────────────────────────┐
│  Layer 4: Explainability    │  SHAP values per record
│  Feature attribution        │  Identifies top contributing feature
└────────────┬────────────────┘
             │
    ▼
Structured audit log entry (per record)
```

---

## Technical detail

### Model (Layer 1)

A small MLP trained in PyTorch:

```
Input (8) → Linear(32) → ReLU → Dropout(0.3)
          → Linear(16) → ReLU → Dropout(0.3)
          → Linear(1)  → Sigmoid
```

Trained with BCE loss, Adam optimiser, 200 epochs. Test accuracy: **81.8%** on held-out data.

### Uncertainty quantification (Layer 2)

Uses **Monte Carlo Dropout**: dropout layers are kept active at inference time and the same input is passed through the model 30 times. The standard deviation across those passes is the uncertainty score.

```python
def mc_uncertainty(model, x, n=30):
    model.train()  # keep dropout active
    with torch.no_grad():
        passes = torch.stack([model(x) for _ in range(n)])
    return passes.mean(0), passes.std(0)
```

High σ indicates the model is unstable on that input — a genuine signal, not a proxy.

### Decision wrapper (Layer 3)

Simple threshold logic applied to (probability, uncertainty) pairs:

| Condition | Decision |
|---|---|
| σ > 0.12 | ESCALATE — high variance |
| 0.35 < p < 0.65 | ESCALATE — low confidence |
| p ≥ 0.65 | RECOMMEND |
| p < 0.35 | CLEAR |

Thresholds are explicit and adjustable. The intent is that they should be set by domain experts, not by the model.

### Explainability (Layer 4)

SHAP (SHapley Additive exPlanations) values computed per record using a background sample of 50 training instances. Each record gets a signed attribution score per feature — positive values push the prediction up, negative values push it down.

The top contributing feature is surfaced in the decision trace.

---

## Dataset

UCI Pima Indians Diabetes dataset — tabular clinical data with 8 features:

`Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`, `DiabetesPedigreeFunction`, `Age`

Binary outcome: diabetes positive / negative.

Chosen because it has a genuine high-stakes decision framing, is well-documented, and is publicly available without credentialing. The architecture is dataset-agnostic — the eICU Collaborative Research Database is the intended next dataset (requires PhysioNet credentialing).

---

## What this is not

This is not a clinical tool. The model is not validated for medical use. The dataset is synthetic-equivalent for prototyping purposes.

The purpose of this project is to demonstrate that **auditability can be designed in** — that a decision pipeline can produce structured, inspectable traces rather than opaque outputs. That design question is independent of the dataset.

---

## Files

```
├── train.py              # PyTorch model training + MC Dropout inference
├── audit.py              # Decision wrapper + SHAP explainability layer
├── dashboard.html        # Interactive audit trace dashboard
├── audit_data.json       # Output: 20 records with full decision traces
├── diabetes.csv          # Dataset
└── README.md
```

---

## Setup

```bash
pip install torch scikit-learn shap numpy pandas
python train.py       # trains model, generates audit_data.json
```

Open `dashboard.html` in a browser to explore the audit traces interactively.

---

## Design motivations

Three questions drove this:

1. **When should a model's output be trusted?** Confidence alone is insufficient — a model can be confidently wrong. MC Dropout surfaces instability that a single forward pass hides.

2. **Who is accountable for the decision?** The audit log treats the model as one input to a decision, not the decision itself. ESCALATE exists so a human can be in the loop where the model is uncertain.

3. **Can the reasoning be inspected?** SHAP attribution makes the feature-level basis of each prediction visible — not as a post-hoc explanation, but as a structured component of the output.

These questions become more consequential at scale. This prototype is small by design — the architecture is the point, not the accuracy.

---

## Next steps

- Replace UCI dataset with eICU clinical data (PhysioNet access pending)
- Add drift detection: flag when live inputs fall outside training distribution
- Extend audit log to include model version, training date, and threshold configuration
- Evaluate calibration: does the model's confidence actually correlate with accuracy?
