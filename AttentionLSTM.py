import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, classification_report
import matplotlib.pyplot as plt
import joblib
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT = os.path.join(BASE_DIR, "data", "btc_usdt_1d.csv")
OUT_DIR = os.path.join(BASE_DIR, "processed")
MODELS_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

WINDOW_SIZE = 30


print("Wczytywanie i generowanie wskaźników...")
df = pd.read_csv(INPUT)
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)


df["return"] = df["close"].pct_change()
df["vol_change"] = df["volume"].pct_change()


df["SMA_7"] = df["close"].rolling(window=7).mean() / df["close"] - 1
df["SMA_14"] = df["close"].rolling(window=14).mean() / df["close"] - 1


delta = df["close"].diff()
gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
rs = gain / (loss + 1e-8)
df["RSI_14"] = 100 - (100 / (1 + rs))


df["volatility_7"] = df["return"].rolling(window=7).std()


df["target_up"] = (df["close"].shift(-1) > df["close"]).astype(int)

df = df.dropna().reset_index(drop=True)

features = [
    "return", "vol_change", "SMA_7", "SMA_14", "RSI_14", "volatility_7",
    "high", "low", "close", "volume"
]

data_X = df[features].values
data_y = df["target_up"].values

X_raw, y_raw = [], []
for i in range(WINDOW_SIZE, len(data_X)):
    X_raw.append(data_X[i - WINDOW_SIZE:i])
    y_raw.append(data_y[i - 1]) 

X_raw = np.array(X_raw)
y_raw = np.array(y_raw)

train_size = int(len(X_raw) * 0.8)


X_train_raw = X_raw[:train_size]
X_test_raw = X_raw[train_size:]
y_train = y_raw[:train_size]
y_test = y_raw[train_size:]


scaler = StandardScaler()

X_train_flat = X_train_raw.reshape(-1, len(features))
scaler.fit(X_train_flat)

X_train = scaler.transform(X_train_flat).reshape(X_train_raw.shape)
X_test = scaler.transform(X_test_raw.reshape(-1, len(features))).reshape(X_test_raw.shape)

np.save(os.path.join(OUT_DIR, "X_test_pro.npy"), X_test)
np.save(os.path.join(OUT_DIR, "y_test_pro.npy"), y_test)
joblib.dump(scaler, os.path.join(OUT_DIR, "scaler_pro.pkl"))


class AttentionLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.3)
        
        self.attention_weights = nn.Linear(hidden_size, 1)
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        
        attn_scores = self.attention_weights(lstm_out)
        attn_weights = torch.softmax(attn_scores, dim=1) 
        

        context_vector = torch.sum(attn_weights * lstm_out, dim=1)
        
        return self.fc(context_vector)

X_train_t = torch.tensor(X_train, dtype=torch.float32)
X_test_t = torch.tensor(X_test, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
y_test_t = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)

train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=64, shuffle=True)

model = AttentionLSTM(input_size=len(features))

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0005, weight_decay=1e-4)

EPOCHS = 60
print(f"\nRozpoczęto trening PRO LSTM (Klasyfikacja + Atencja) na {len(X_train)} próbkach...")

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
        
    if (epoch + 1) % 10 == 0:

        model.eval()
        with torch.no_grad():
            test_logits = model(X_test_t)
            test_preds = (torch.sigmoid(test_logits) > 0.5).float()
            acc = accuracy_score(y_test_t.numpy(), test_preds.numpy())
            avg_loss = epoch_loss / len(train_loader)
            print(f"Epoka {epoch+1}/{EPOCHS} | Train Loss: {avg_loss:.4f} | Test Accuracy: {acc*100:.2f}%")

model_path = os.path.join(MODELS_DIR, "lstm_pro_classifier.pth")
torch.save(model.state_dict(), model_path)
print(f"\nZapisano model: {model_path}")


model.eval()
with torch.no_grad():
    final_preds = (torch.sigmoid(model(X_test_t)) > 0.5).numpy()
    print("\nSzczegółowy raport skuteczności (Zbiór testowy):")
    print(classification_report(y_test, final_preds, target_names=["Spadek (0)", "Wzrost (1)"]))