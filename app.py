import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ==============================================================================
# 1. PEMUATAN DATA & FEATURE ENGINEERING (18 FITUR PENUH - TANPA ELIMINASI)
# ==============================================================================
url = "https://raw.githubusercontent.com/04231073/Smart_City_MultiZone_Load_Forecasting/refs/heads/main/Tetuan%20City%20power%20consumption.csv"
df = pd.read_csv("Tetuan City power consumption.csv") if os.path.exists("Tetuan City power consumption.csv") else pd.read_csv(url)
df.columns = df.columns.str.replace(r"\s+", " ", regex=True).str.strip()
df["DateTime"] = pd.to_datetime(df["DateTime"])
df = df.sort_values("DateTime").reset_index(drop=True)

df["Hour"] = df["DateTime"].dt.hour + df["DateTime"].dt.minute / 60.0
df["DayOfWeek"] = df["DateTime"].dt.dayofweek
df["Hour_sin"] = np.sin(2 * np.pi * df["Hour"] / 24.0)
df["Hour_cos"] = np.cos(2 * np.pi * df["Hour"] / 24.0)
df["DayOfWeek_sin"] = np.sin(2 * np.pi * df["DayOfWeek"] / 7.0)
df["DayOfWeek_cos"] = np.cos(2 * np.pi * df["DayOfWeek"] / 7.0)

target_cols = ["Zone 1 Power Consumption", "Zone 2 Power Consumption", "Zone 3 Power Consumption"]
for idx, col in enumerate(target_cols, 1):
    df[f"Z{idx}_Lag_1"] = df[col].shift(1)
    df[f"Z{idx}_Lag_6"] = df[col].shift(6)
    df[f"Z{idx}_Lag_144"] = df[col].shift(144)

df = df.dropna().reset_index(drop=True)

all_feature_cols = [
    "Temperature", "Humidity", "Wind Speed", "general diffuse flows", "diffuse flows",
    "Hour_sin", "Hour_cos", "DayOfWeek_sin", "DayOfWeek_cos",
    "Z1_Lag_1", "Z1_Lag_6", "Z1_Lag_144",
    "Z2_Lag_1", "Z2_Lag_6", "Z2_Lag_144",
    "Z3_Lag_1", "Z3_Lag_6", "Z3_Lag_144"
]

n_total = len(df)
n_train = int(0.70 * n_total)
n_val = int(0.15 * n_total)

df_train = df.iloc[:n_train].copy()
df_val = df.iloc[n_train:n_train + n_val].copy()
df_test = df.iloc[n_train + n_val:].copy()

scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_train_all = scaler_X.fit_transform(df_train[all_feature_cols])
y_train_all = scaler_y.fit_transform(df_train[target_cols])
X_val_all = scaler_X.transform(df_val[all_feature_cols])
y_val_all = scaler_y.transform(df_val[target_cols])
X_test_all = scaler_X.transform(df_test[all_feature_cols])
y_test_all = scaler_y.transform(df_test[target_cols])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def create_sequences(X, y, seq_len=144):
    xs, ys = [], []
    for i in range(len(X) - seq_len):
        xs.append(X[i:i + seq_len])
        ys.append(y[i + seq_len])
    return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.float32)

# ==============================================================================
# 2. MODEL RNN TANPA ELIMINASI FITUR (18/18 FITUR AKTIF)
# ==============================================================================
class MultiZoneRNN(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, output_dim=3):
        super().__init__()
        self.rnn = nn.RNN(input_dim, hidden_dim, num_layers=1, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(out[:, -1, :])

def train_and_eval_rnn_full(seed=42, epochs=12, batch_size=256, hidden_dim=64, lr=0.001, seq_len=144):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    X_tr, y_tr = create_sequences(X_train_all, y_train_all, seq_len)
    X_va, y_va = create_sequences(X_val_all, y_val_all, seq_len)
    X_te, y_te = create_sequences(X_test_all, y_test_all, seq_len)

    train_loader = DataLoader(TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr)), batch_size=batch_size, shuffle=True)
    model = MultiZoneRNN(len(all_feature_cols), hidden_dim=hidden_dim).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for _ in range(epochs):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        val_preds = model(torch.tensor(X_va).to(device)).cpu().numpy()
        val_mse = float(mean_squared_error(y_va, val_preds))
        test_preds_scaled = model(torch.tensor(X_te).to(device)).cpu().numpy()

    y_pred_kw = scaler_y.inverse_transform(test_preds_scaled)
    y_true_kw = scaler_y.inverse_transform(y_te)
    return val_mse, y_true_kw, y_pred_kw

# ==============================================================================
# 3. EKSEKUSI & VISUALISASI GRAFIK FORECASTING TIAP SEED (42, 123, 2026)
# ==============================================================================
SEEDS = [42, 123, 2026]
all_seed_metrics = []
all_seed_forecasts = []
forecast_plot_data = {}

for s in SEEDS:
    print(f">>> Melatih Model B Tanpa Eliminasi (18 Fitur Penuh) | Seed {s}...")
    val_mse_s, y_true_kw, y_pred_kw = train_and_eval_rnn_full(seed=s, epochs=12)

    rmse_s = float(np.sqrt(mean_squared_error(y_true_kw, y_pred_kw)))
    mae_s = float(mean_absolute_error(y_true_kw, y_pred_kw))
    r2_s = float(r2_score(y_true_kw, y_pred_kw))

    forecast_plot_data[s] = {
        "y_true": y_true_kw,
        "y_pred": y_pred_kw,
        "rmse": rmse_s,
        "r2": r2_s
    }

    all_seed_metrics.append({
        "Varian": "Tanpa Eliminasi (18 Fitur Penuh)",
        "Seed": s,
        "Jumlah_Fitur": 18,
        "Fitur_Terpilih": ", ".join(all_feature_cols),
        "Fitur_Dieliminasi": "Tidak ada (0 Dieliminasi)",
        "Val_MSE": round(val_mse_s, 5),
        "Test_RMSE_kW": round(rmse_s, 2),
        "Test_MAE_kW": round(mae_s, 2),
        "Test_R2": round(r2_s, 4)
    })

    for idx_t in range(min(300, len(y_true_kw))):
        all_seed_forecasts.append({
            "Varian": "Tanpa Eliminasi (18 Fitur Penuh)",
            "Seed": s,
            "Step": idx_t + 1,
            "Actual_Z1_kW": round(float(y_true_kw[idx_t, 0]), 2),
            "Pred_Z1_kW": round(float(y_pred_kw[idx_t, 0]), 2),
            "Actual_Z2_kW": round(float(y_true_kw[idx_t, 1]), 2),
            "Pred_Z2_kW": round(float(y_pred_kw[idx_t, 1]), 2),
            "Actual_Z3_kW": round(float(y_true_kw[idx_t, 2]), 2),
            "Pred_Z3_kW": round(float(y_pred_kw[idx_t, 2]), 2),
        })

pd.DataFrame(all_seed_metrics).to_csv("eval_model_B_tanpa_eliminasi_all_seeds.csv", index=False)
pd.DataFrame(all_seed_forecasts).to_csv("forecast_model_B_tanpa_eliminasi_all_seeds.csv", index=False)

# ==============================================================================
# 4. PLOT GRAFIK FORECASTING TIAP SEED (3 SEED x 3 ZONA)
# ==============================================================================
fig, axes = plt.subplots(len(SEEDS), 3, figsize=(18, 11), sharex=True)
plot_steps = 200  # 200 langkah pertama data uji (~33 jam)

for row_idx, s in enumerate(SEEDS):
    data_s = forecast_plot_data[s]
    for z_idx in range(3):
        ax = axes[row_idx, z_idx]
        ax.plot(data_s["y_true"][:plot_steps, z_idx], label="Aktual (kW)", color="#0F172A", linewidth=1.6)
        ax.plot(data_s["y_pred"][:plot_steps, z_idx], label="Prediksi Tanpa Eliminasi", color="#D97706", linestyle="--", linewidth=1.5)
        ax.set_title(f"Seed {s} (18/18 Fitur Penuh) — Zone {z_idx+1}\nRMSE: {data_s['rmse']:.2f} kW | R²: {data_s['r2']:.4f}", fontsize=10, fontweight="bold")
        ax.grid(True, alpha=0.3)
        if z_idx == 0:
            ax.set_ylabel("Daya Listrik (kW)", fontsize=9)
        if row_idx == len(SEEDS) - 1:
            ax.set_xlabel("Langkah Waktu Uji (10 Menit)", fontsize=9)
        if row_idx == 0 and z_idx == 2:
            ax.legend(loc="upper right", fontsize=8)

plt.suptitle("Grafik Hasil Forecasting Model B — TANPA ELIMINASI FITUR (Semua Seed: 42, 123, 2026)", fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig("grafik_forecasting_model_B_tanpa_eliminasi_semua_seed.png", dpi=200, bbox_inches="tight")
plt.show()
