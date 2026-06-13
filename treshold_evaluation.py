import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import precision_score
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "processed")
MODELS_DIR = os.path.join(BASE_DIR, "models")


X_test = np.load(os.path.join(OUT_DIR, "X_test_pro.npy"))
y_test = np.load(os.path.join(OUT_DIR, "y_test_pro.npy"))
X_test_t = torch.tensor(X_test, dtype=torch.float32)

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

model = AttentionLSTM(input_size=X_test.shape[2])
model.load_state_dict(torch.load(os.path.join(MODELS_DIR, "lstm_pro_classifier.pth"), map_location="cpu", weights_only=True))
model.eval()

with torch.no_grad():
    logits = model(X_test_t)
    probabilities = torch.sigmoid(logits).numpy().reshape(-1)

thresholds = [0.50, 0.505, 0.506, 0.507, 0.51]

print("=== ANALIZA PROGÓW UFNOŚCI DLA SYGNAŁÓW KUPNA ===")
print(f"Całkowita liczba dni testowych: {len(y_test)}\n")

for t in thresholds:
    predictions = (probabilities > t).astype(int)
    
    trades_taken = np.sum(predictions)
    
    if trades_taken > 0:
        precision = precision_score(y_test, predictions, zero_division=0)
        print(f"Próg ufności: > {t*100:.3f}%")
        print(f"  -> Wykonano transakcji: {trades_taken} ({(trades_taken/len(y_test))*100:.1f}% czasu na rynku)")
        print(f"  -> Precyzja (Trafność): {precision*100:.2f}%\n")
    else:
        print(f"Próg ufności: > {t*100:.3f}%")
        print("  -> Model nie był na tyle pewny, by wykonać JAKĄKOLWIEK transakcję.\n")