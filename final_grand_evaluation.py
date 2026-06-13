import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "processed")
MODELS_DIR = os.path.join(BASE_DIR, "models")


X_test = np.load(os.path.join(OUT_DIR, "X_test_pro.npy"))
y_test = np.load(os.path.join(OUT_DIR, "y_test_pro.npy"))

X_test_t = torch.tensor(X_test, dtype=torch.float32)


X_test_flat = X_test[:, -1, :] 

class AttentionLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.3)
        self.attention_weights = nn.Linear(hidden_size, 1)
        self.fc = nn.Sequential(nn.Linear(hidden_size, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 1))

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        attn_scores = self.attention_weights(lstm_out)
        attn_weights = torch.softmax(attn_scores, dim=1)
        context_vector = torch.sum(attn_weights * lstm_out, dim=1)
        return self.fc(context_vector)

model_lstm = AttentionLSTM(input_size=X_test.shape[2])
model_lstm.load_state_dict(torch.load(os.path.join(MODELS_DIR, "lstm_pro_classifier.pth"), map_location="cpu", weights_only=True))
model_lstm.eval()

model_xgb = xgb.XGBClassifier()
model_xgb.load_model(os.path.join(MODELS_DIR, "xgboost_classifier.json"))


with torch.no_grad():
    lstm_logits = model_lstm(X_test_t)
    lstm_preds = (torch.sigmoid(lstm_logits) > 0.5).numpy().astype(int).reshape(-1)


xgb_preds = model_xgb.predict(X_test_flat)


np.random.seed(42)
random_preds = np.random.randint(0, 2, size=len(y_test))

always_zero_preds = np.zeros_like(y_test)

def print_metrics(name, y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)

    prec_up = precision_score(y_true, y_pred, zero_division=0)
    recall_up = recall_score(y_true, y_pred, zero_division=0)

    prec_down = precision_score(y_true, y_pred, pos_label=0, zero_division=0)
    recall_down = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
    
    print(f"\n--- {name} ---")
    print(f"Skuteczność (Accuracy): {acc*100:.2f}%")
    print(f"Zdolność wykrywania WZROSTÓW (Recall 1): {recall_up*100:.2f}%")
    print(f"Zdolność wykrywania SPADKÓW  (Recall 0): {recall_down*100:.2f}%")
    print("-" * 30)

print("\nZestawienie modeli na danych testowych:")
print_metrics("Baseline 1: Rzut Monetą (50/50)", y_test, random_preds)
print_metrics("Baseline 2: Zawsze Spadek (Pesymista)", y_test, always_zero_preds)
print_metrics("Deep Learning: PRO LSTM z Atencją", y_test, lstm_preds)
print_metrics("Gradient Boosting: XGBoost", y_test, xgb_preds)
