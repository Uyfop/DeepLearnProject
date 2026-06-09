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

X_test_tensor = torch.tensor(X_test, dtype=torch.float32)

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_output = lstm_out[:, -1, :]
        return self.fc(last_output)

model = LSTMModel(input_size=X_test.shape[2])
model.load_state_dict(torch.load("models/lstm_model.pth", map_location="cpu"))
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
plt.plot(pred_prices, label="Predykcja LSTM")
plt.title("LSTM — predykcja ceny BTC")
plt.xlabel("Dni testowe")
plt.ylabel("Cena USD")
plt.legend()
plt.savefig("plots/lstm_prediction.png")
plt.show()

print("Zapisano wykres: plots/lstm_prediction.png")