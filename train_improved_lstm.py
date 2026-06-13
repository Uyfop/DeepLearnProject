import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import joblib
import os

# Konfiguracja ścieżek
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Bezpieczne łączenie ścieżek, które zadziała na każdym systemie i z każdego miejsca
INPUT = os.path.join(BASE_DIR, "data", "btc_usdt_1d.csv")
OUT_DIR = os.path.join(BASE_DIR, "processed")
MODELS_DIR = os.path.join(BASE_DIR, "models")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

WINDOW_SIZE = 30
TARGET_COL = "future_return"

# ---------------------------------------------------------
# 1. PRZYGOTOWANIE DANYCH (Teraz przewidujemy % zwrotu!)
# ---------------------------------------------------------
print("Wczytywanie i przetwarzanie danych...")
df = pd.read_csv(INPUT)
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

# Inżynieria cech
df["return"] = df["close"].pct_change()
df["high_low_range"] = (df["high"] - df["low"]) / df["close"]
df["open_close_range"] = (df["close"] - df["open"]) / df["open"]
df["volume_change"] = df["volume"].pct_change()

# NASZ NOWY CEL: Zwrot procentowy w DNIU JUTRZEJSZYM
df["future_return"] = df["return"].shift(-1)

df = df.dropna().reset_index(drop=True)

features = [
    "open", "high", "low", "close", "volume", 
    "quote_asset_volume", "number_of_trades", 
    "return", "high_low_range", "open_close_range", "volume_change"
]

data_X = df[features].values
data_y = df[TARGET_COL].values # Surowe procenty, bez skalowania!

# Używamy StandardScaler (odporny na nowe maksima cenowe)
scaler = StandardScaler()
scaled_X = scaler.fit_transform(data_X)

X, y = [], []
for i in range(WINDOW_SIZE, len(scaled_X)):
    X.append(scaled_X[i - WINDOW_SIZE:i]) # 30 dni danych
    y.append(data_y[i - 1]) # Chcemy przewidzieć zwrot, który nastąpi na koniec tego okna

X = np.array(X)
y = np.array(y)

# Podział chronologiczny
train_size = int(len(X) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

# Zapis tensorów i scalera pod kątem ewaluacji
np.save(f"{OUT_DIR}/X_train_ret.npy", X_train)
np.save(f"{OUT_DIR}/X_test_ret.npy", X_test)
np.save(f"{OUT_DIR}/y_train_ret.npy", y_train)
np.save(f"{OUT_DIR}/y_test_ret.npy", y_test)
joblib.dump(scaler, f"{OUT_DIR}/scaler_return.pkl")

# ---------------------------------------------------------
# 2. MODEL I TRENING
# ---------------------------------------------------------
X_train_t = torch.tensor(X_train, dtype=torch.float32)
X_test_t = torch.tensor(X_test, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
y_test_t = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)

train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=32, shuffle=True)

class ImprovedLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.3)
        # Dodana Batch Normalization dla stabilizacji uczenia
        self.bn = nn.BatchNorm1d(hidden_size) 
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 1) # Zwraca pojedynczy ułamek (np. 0.015)
        )

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_output = lstm_out[:, -1, :]
        bn_output = self.bn(last_output)
        return self.fc(bn_output)

model = ImprovedLSTM(input_size=X_train.shape[2])
criterion = nn.MSELoss()
# Dodajemy L2 Regularization (weight_decay), aby zapobiec przeuczeniu
optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)

EPOCHS = 80
train_losses, test_losses = [], []

print(f"\nRozpoczęto trening na {len(X_train)} próbkach...")
for epoch in range(EPOCHS):
    model.train()
    epoch_loss = 0
    for xb, yb in train_loader:
        pred = model(xb)
        loss = criterion(pred, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
        
    avg_train_loss = epoch_loss / len(train_loader)
    
    model.eval()
    with torch.no_grad():
        test_pred = model(X_test_t)
        test_loss = criterion(test_pred, y_test_t).item()
        
    train_losses.append(avg_train_loss)
    test_losses.append(test_loss)
    
    if (epoch + 1) % 10 == 0:
        print(f"Epoka {epoch+1}/{EPOCHS} | Train Loss (MSE): {avg_train_loss:.6f} | Test Loss (MSE): {test_loss:.6f}")

torch.save(model.state_dict(), f"{MODELS_DIR}/lstm_return_model.pth")
print(f"\nZapisano model: {MODELS_DIR}/lstm_return_model.pth")

plt.figure(figsize=(10, 5))
plt.plot(train_losses, label="Train loss")
plt.plot(test_losses, label="Test loss")
plt.xlabel("Epoka")
plt.ylabel("MSE Loss")
plt.legend()
plt.title("Ulepszony LSTM - historia uczenia (target: zwrot %)")
plt.savefig(f"{PLOTS_DIR}/lstm_return_loss.png")
print(f"Zapisano wykres błędu: {PLOTS_DIR}/lstm_return_loss.png")