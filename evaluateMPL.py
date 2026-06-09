import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import joblib
import os
from sklearn.metrics import mean_absolute_error, mean_squared_error

os.makedirs("plots", exist_ok=True)

X_test = np.load("processed/X_test.npy")
y_test = np.load("processed/y_test.npy")

scaler = joblib.load("processed/scaler.pkl")
features = joblib.load("processed/features.pkl")

target_index = features.index("close")

X_test_flat = X_test.reshape(X_test.shape[0], -1)

X_test_tensor = torch.tensor(X_test_flat, dtype=torch.float32)


class MLP(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.net(x)


model = MLP(X_test_flat.shape[1])
model.load_state_dict(torch.load("models/mlp_model.pth", map_location="cpu"))
model.eval()

with torch.no_grad():
    pred_scaled = model(X_test_tensor).numpy().reshape(-1)


def inverse_close(values_scaled):
    dummy = np.zeros((len(values_scaled), len(features)))
    dummy[:, target_index] = values_scaled
    return scaler.inverse_transform(dummy)[:, target_index]


pred_prices = inverse_close(pred_scaled)
true_prices = inverse_close(y_test)

mae = mean_absolute_error(true_prices, pred_prices)
rmse = np.sqrt(mean_squared_error(true_prices, pred_prices))

print(f"MAE:  {mae:.2f} USD")
print(f"RMSE: {rmse:.2f} USD")

plt.figure(figsize=(12, 6))
plt.plot(true_prices, label="Prawdziwa cena BTC")
plt.plot(pred_prices, label="Predykcja MLP")
plt.title("MLP — predykcja ceny BTC")
plt.xlabel("Dni testowe")
plt.ylabel("Cena USD")
plt.legend()
plt.savefig("plots/mlp_prediction.png")
plt.show()

print("Zapisano wykres: plots/mlp_prediction.png")