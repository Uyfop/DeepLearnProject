import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import classification_report, accuracy_score
import matplotlib.pyplot as plt
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT = os.path.join(BASE_DIR, "data", "btc_usdt_1d.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

WINDOW_SIZE = 30 # Zostawiamy dla wyrównania dni testowych z modelem LSTM

# ---------------------------------------------------------
# 1. INŻYNIERIA CECH
# ---------------------------------------------------------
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

features = ["return", "vol_change", "SMA_7", "SMA_14", "RSI_14", "volatility_7", "high", "low", "close", "volume"]

data_X = df[features].values
data_y = df["target_up"].values

# ---------------------------------------------------------
# 2. PRZYGOTOWANIE DANYCH (Płaskie wiersze zamiast okien 3D)
# ---------------------------------------------------------
X_raw, y_raw = [], []
for i in range(WINDOW_SIZE, len(data_X)):
    # Bierzemy tylko "dzisiejszy" zestaw 10 wskaźników
    X_raw.append(data_X[i - 1]) 
    y_raw.append(data_y[i - 1])

X_raw = np.array(X_raw)
y_raw = np.array(y_raw)

train_size = int(len(X_raw) * 0.8)

X_train = X_raw[:train_size]
X_test = X_raw[train_size:]
y_train = y_raw[:train_size]
y_test = y_raw[train_size:]

print(f"Rozpoczęto trening XGBoost na {len(X_train)} próbkach...")

# ---------------------------------------------------------
# 3. TRENING MODELU XGBOOST
# ---------------------------------------------------------
model = xgb.XGBClassifier(
    n_estimators=200,        # Ilość drzew
    learning_rate=0.05,      # Wolniejsze uczenie zazwyczaj daje lepszą generalizację
    max_depth=4,             # Płytkie drzewa zapobiegają uczeniu się szumu na pamięć
    subsample=0.8,           # Losowanie wierszy
    colsample_bytree=0.8,    # Losowanie kolumn (cech)
    random_state=42,
    eval_metric='logloss'
)

model.fit(X_train, y_train)

# ---------------------------------------------------------
# 4. EWALUACJA
# ---------------------------------------------------------
preds = model.predict(X_test)

print("\n=== RAPORT XGBOOST (Zbiór testowy) ===")
print(classification_report(y_test, preds, target_names=["Spadek (0)", "Wzrost (1)"]))

model_path = os.path.join(MODELS_DIR, "xgboost_classifier.json")
model.save_model(model_path)
print(f"\nZapisano model: {model_path}")

# ---------------------------------------------------------
# 5. GENEROWANIE WYKRESU WAŻNOŚCI CECH
# ---------------------------------------------------------
# Przypisujemy prawdziwe nazwy kolumn, żeby wykres był czytelny
model.get_booster().feature_names = features

plt.figure(figsize=(10, 6))
# 'gain' pokazuje, jak mocno dana cecha poprawiała trafność predykcji
xgb.plot_importance(model, importance_type='gain', max_num_features=10, 
                    title='Ważność Cech - Zysk Informacyjny (XGBoost)', 
                    xlabel='Zysk (Gain)', ylabel='Wskaźniki giełdowe',
                    color='teal')
plt.tight_layout()

plot_path = os.path.join(PLOTS_DIR, "xgboost_feature_importance.png")
plt.savefig(plot_path)
print(f"Zapisano wykres ważności cech: {plot_path}")