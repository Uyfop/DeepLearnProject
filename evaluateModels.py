import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import joblib
import os
from sklearn.metrics import mean_absolute_error, mean_squared_error


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "processed")
MODELS_DIR = os.path.join(BASE_DIR, "models")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")

os.makedirs(PLOTS_DIR, exist_ok=True)


print("Ładowanie danych...")
# Stare dane (pod modele ceny)
X_test_old = np.load(os.path.join(OUT_DIR, "X_test.npy"))
y_test_old = np.load(os.path.join(OUT_DIR, "y_test.npy"))
scaler_old = joblib.load(os.path.join(OUT_DIR, "scaler.pkl"))
features = joblib.load(os.path.join(OUT_DIR, "features.pkl"))
target_index = features.index("close")


X_test_new = np.load(os.path.join(OUT_DIR, "X_test_ret.npy"))


X_test_tensor_lstm = torch.tensor(X_test_old, dtype=torch.float32)
X_test_flat = X_test_old.reshape(X_test_old.shape[0], -1)
X_test_tensor_mlp = torch.tensor(X_test_flat, dtype=torch.float32)
X_test_tensor_improved = torch.tensor(X_test_new, dtype=torch.float32)


class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Sequential(nn.Linear(hidden_size, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1))
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        return self.fc(lstm_out[:, -1, :])

class MLP(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 1)
        )
    def forward(self, x):
        return self.net(x)

class ImprovedLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.3)
        self.bn = nn.BatchNorm1d(hidden_size)
        self.fc = nn.Sequential(nn.Linear(hidden_size, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 1))
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        return self.fc(self.bn(lstm_out[:, -1, :]))


print("Wczytywanie modeli z dysku...")
model_lstm = LSTMModel(input_size=X_test_old.shape[2])
model_lstm.load_state_dict(torch.load(os.path.join(MODELS_DIR, "lstm_model.pth"), map_location="cpu", weights_only=True))
model_lstm.eval()

model_mlp = MLP(input_size=X_test_flat.shape[1])
model_mlp.load_state_dict(torch.load(os.path.join(MODELS_DIR, "mlp_model.pth"), map_location="cpu", weights_only=True))
model_mlp.eval()

model_improved = ImprovedLSTM(input_size=X_test_new.shape[2])
model_improved.load_state_dict(torch.load(os.path.join(MODELS_DIR, "lstm_return_model.pth"), map_location="cpu", weights_only=True))
model_improved.eval()

print("Generowanie predykcji...")
with torch.no_grad():
    pred_lstm_scaled = model_lstm(X_test_tensor_lstm).numpy().reshape(-1)
    pred_mlp_scaled = model_mlp(X_test_tensor_mlp).numpy().reshape(-1)
    pred_improved_returns = model_improved(X_test_tensor_improved).numpy().reshape(-1)

def inverse_close(values_scaled):
    dummy = np.zeros((len(values_scaled), len(features)))
    dummy[:, target_index] = values_scaled
    return scaler_old.inverse_transform(dummy)[:, target_index]


true_prices_raw = inverse_close(y_test_old)
price_today_raw = inverse_close(X_test_old[:, -1, target_index])


pred_lstm_raw = inverse_close(pred_lstm_scaled)
pred_mlp_raw = inverse_close(pred_mlp_scaled)

min_len = min(len(true_prices_raw), len(pred_improved_returns))

true_prices = true_prices_raw[-min_len:]
price_today = price_today_raw[-min_len:]
pred_lstm = pred_lstm_raw[-min_len:]
pred_mlp = pred_mlp_raw[-min_len:]
pred_improved_returns = pred_improved_returns[-min_len:]


pred_improved_price = price_today * (1 + pred_improved_returns)


def evaluate_model(name, y_true, y_pred, y_today):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    actual_dir = np.sign(y_true - y_today)
    pred_dir = np.sign(y_pred - y_today)
    da = np.mean(actual_dir == pred_dir) * 100
    
    print(f"--- {name} ---")
    print(f"MAE:  {mae:.2f} USD")
    print(f"RMSE: {rmse:.2f} USD")
    print(f"Kierunek (DA): {da:.2f}% trafności\n")

print("\n=== RAPORT EWALUACYJNY ===")
evaluate_model("Model Naiwny (kopiowanie z wczoraj)", true_prices, price_today, price_today)
evaluate_model("STARY LSTM (cena)", true_prices, pred_lstm, price_today)
evaluate_model("STARY MLP (cena)", true_prices, pred_mlp, price_today)
evaluate_model("NOWY LSTM (zwrot % -> cena)", true_prices, pred_improved_price, price_today)


def run_backtest(predictions, true_prices, price_today, starting_capital=10000, fee=0.001):
    capital = starting_capital
    portfolio_value = []
    in_position = False
    
    for i in range(len(predictions)):
        predicted_direction = predictions[i] - price_today[i]
        actual_return = (true_prices[i] - price_today[i]) / price_today[i]
        
        signal_buy = predicted_direction > 0
        
        if signal_buy and not in_position:
            capital *= (1 - fee)
            in_position = True
        elif not signal_buy and in_position:
            capital *= (1 - fee)
            in_position = False
            
        if in_position:
            capital *= (1 + actual_return)
        portfolio_value.append(capital)
    return portfolio_value

bh_returns = (true_prices - true_prices[0]) / true_prices[0]
portfolio_bh = 10000 * (1 + bh_returns)

port_lstm = run_backtest(pred_lstm, true_prices, price_today)
port_mlp = run_backtest(pred_mlp, true_prices, price_today)
port_improved = run_backtest(pred_improved_price, true_prices, price_today)

print("=== WYNIKI SYMULACJI (KAPITAŁ POCZĄTKOWY: 10 000 USD) ===")
print(f"Kup i trzymaj:       {portfolio_bh[-1]:.2f} USD")
print(f"Stary LSTM (Cena):   {port_lstm[-1]:.2f} USD")
print(f"Stary MLP (Cena):    {port_mlp[-1]:.2f} USD")
print(f"Nowy LSTM (Zwrot %): {port_improved[-1]:.2f} USD")


plt.figure(figsize=(15, 10))

plt.subplot(2, 1, 1)
plt.plot(true_prices, label="Prawdziwa cena BTC", color='black', linewidth=1.5)
plt.plot(pred_lstm, label="Stary LSTM (zła skala)", alpha=0.5, linestyle='--')
plt.plot(pred_improved_price, label="Nowy LSTM (odporny na skalę)", alpha=0.9, color='red')
plt.title("Porównanie predykcji cen (Stare vs Nowe podejście)")
plt.ylabel("Cena (USD)")
plt.legend()

plt.subplot(2, 1, 2)
plt.plot(portfolio_bh, label="Buy & Hold", color='black', linestyle='--')
plt.plot(port_lstm, label="Kapitał: Stary LSTM")
plt.plot(port_mlp, label="Kapitał: Stary MLP")
plt.plot(port_improved, label="Kapitał: Nowy LSTM (Zwrot %)", color='red', linewidth=2)
plt.title("Symulacja portfela z prowizją 0.1%")
plt.ylabel("Wartość portfela (USD)")
plt.xlabel("Dni testowe")
plt.legend()

plt.tight_layout()
save_path = os.path.join(PLOTS_DIR, "grand_evaluation.png")
plt.savefig(save_path)
print(f"\nZapisano zbiorczy wykres porównawczy: {save_path}")