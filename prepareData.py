import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import os

INPUT = "data/btc_usdt_1d.csv"
OUT_DIR = "processed"

WINDOW_SIZE = 30
TARGET_COL = "close"

os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(INPUT)
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

# proste dodatkowe cechy
df["return"] = df["close"].pct_change()
df["high_low_range"] = (df["high"] - df["low"]) / df["close"]
df["open_close_range"] = (df["close"] - df["open"]) / df["open"]
df["volume_change"] = df["volume"].pct_change()

df = df.dropna().reset_index(drop=True)

features = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_asset_volume",
    "number_of_trades",
    "return",
    "high_low_range",
    "open_close_range",
    "volume_change"
]

data = df[features].values

scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(data)

X = []
y = []

target_index = features.index(TARGET_COL)

for i in range(WINDOW_SIZE, len(scaled_data)):
    X.append(scaled_data[i - WINDOW_SIZE:i])
    y.append(scaled_data[i, target_index])

X = np.array(X)
y = np.array(y)

# split czasowy, bez shuffle
train_size = int(len(X) * 0.8)

X_train = X[:train_size]
X_test = X[train_size:]

y_train = y[:train_size]
y_test = y[train_size:]

np.save(f"{OUT_DIR}/X_train.npy", X_train)
np.save(f"{OUT_DIR}/X_test.npy", X_test)
np.save(f"{OUT_DIR}/y_train.npy", y_train)
np.save(f"{OUT_DIR}/y_test.npy", y_test)

# zapisujemy scaler info pomocniczo
import joblib
joblib.dump(scaler, f"{OUT_DIR}/scaler.pkl")
joblib.dump(features, f"{OUT_DIR}/features.pkl")

print("Gotowe")
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)
print("Features:", features)