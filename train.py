"""
train.py
Trains a PyTorch MLP on the UCI Diabetes dataset.
Outputs: trained model weights (model.pt), scaler (scaler.pkl), audit_data.json
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle
import json
import os
import generate_data

FEATURE_NAMES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
]
RANDOM_SEED = 42
EPOCHS = 200
LEARNING_RATE = 0.01
DROPOUT_P = 0.3
MC_PASSES = 30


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
    """
    Monte Carlo Dropout: run n forward passes with dropout active.
    Returns mean prediction and standard deviation (uncertainty proxy).
    """
    model.train()  # keep dropout active at inference
    with torch.no_grad():
        passes = torch.stack([model(x_tensor) for _ in range(n_passes)])
    model.eval()
    return passes.mean(0).numpy(), passes.std(0).numpy()


def train(data_path="diabetes.csv"):
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    # If the dataset is missing, generate a synthetic one so training can proceed
    if not os.path.exists(data_path):
        print(f"Data file '{data_path}' not found — generating synthetic dataset.")
        generate_data.generate()

    df = pd.read_csv(data_path)
    X = df.drop("Outcome", axis=1).values.astype(np.float32)
    y = df["Outcome"].values.astype(np.float32)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X).astype(np.float32)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=RANDOM_SEED
    )

    model = DiabetesNet()
    optimiser = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.BCELoss()

    X_t = torch.tensor(X_train)
    y_t = torch.tensor(y_train)

    print("Training...")
    for epoch in range(EPOCHS):
        model.train()
        optimiser.zero_grad()
        loss = criterion(model(X_t), y_t)
        loss.backward()
        optimiser.step()
        if (epoch + 1) % 50 == 0:
            print(f"  Epoch {epoch+1}/{EPOCHS}  loss={loss.item():.4f}")

    model.eval()
    X_te = torch.tensor(X_test)
    with torch.no_grad():
        test_preds = model(X_te).numpy()
    accuracy = ((test_preds > 0.5) == y_test).mean()
    print(f"Test accuracy: {accuracy:.3f}")

    torch.save(model.state_dict(), "model.pt")
    with open("scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    print("Saved: model.pt, scaler.pkl")
    return model, scaler, X_test, y_test, accuracy


if __name__ == "__main__":
    train()
