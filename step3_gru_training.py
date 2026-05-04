"""
Step 3 (session-based split): GRU Training
===========================================
Input  : X_train.npy, y_train.npy, X_val.npy, y_val.npy  (จาก Step 2)
Output : gru_model_best.pt, training_curve.png, train_result.png
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

INPUT_DIR  = r"C:\Users\ploy\Desktop\ML\GRU_2\processed_periodic_drop\4th_version\step2_features_windows"
OUTPUT_DIR = r"C:\Users\ploy\Desktop\ML\GRU_2\processed_periodic_drop\4th_version\step3_gru_training"

INPUT_SIZE  = 5
HIDDEN_SIZE = 32
NUM_LAYERS  = 2
DROPOUT     = 0.3

BATCH_SIZE  = 128
EPOCHS      = 100
LR          = 1e-3
PATIENCE    = 10
SEED        = 42


# ─────────────────────────────────────────────
# DATASET / MODEL / TRAIN / EVAL  (เหมือนเดิม)
# ─────────────────────────────────────────────

class DropDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
    def __len__(self):
        return len(self.y)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class GRUDropCorrector(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout):
        super().__init__()
        self.gru = nn.GRU(input_size=input_size, hidden_size=hidden_size,
                          num_layers=num_layers, batch_first=True,
                          dropout=dropout if num_layers > 1 else 0.0)
        self.fc  = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1)
        )
    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :]).squeeze(-1)


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total = 0.0
    for X_b, y_b in loader:
        X_b, y_b = X_b.to(device), y_b.to(device)
        optimizer.zero_grad()
        loss = criterion(model(X_b), y_b)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(y_b)
    return total / len(loader.dataset)


def evaluate(model, loader, criterion, device):
    model.eval()
    total, preds, labels = 0.0, [], []
    with torch.no_grad():
        for X_b, y_b in loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            pred = model(X_b)
            total += criterion(pred, y_b).item() * len(y_b)
            preds.append(pred.cpu().numpy())
            labels.append(y_b.cpu().numpy())
    return (total / len(loader.dataset),
            np.concatenate(preds), np.concatenate(labels))


class EarlyStopping:
    def __init__(self, patience, save_path):
        self.patience   = patience
        self.save_path  = save_path
        self.best_loss  = float('inf')
        self.counter    = 0
        self.best_epoch = 0
    def step(self, val_loss, epoch, model):
        if val_loss < self.best_loss:
            self.best_loss  = val_loss
            self.best_epoch = epoch
            self.counter    = 0
            torch.save(model.state_dict(), self.save_path)
            return False
        self.counter += 1
        return self.counter >= self.patience


# ─────────────────────────────────────────────
# PLOT
# ─────────────────────────────────────────────

def plot_training_curve(train_losses, val_losses, best_epoch, save_path):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(train_losses, label='Train Loss')
    ax.plot(val_losses,   label='Val Loss')
    ax.axvline(best_epoch - 1, color='red', linestyle='--',
               alpha=0.6, label=f'Best epoch={best_epoch}')
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Huber Loss")
    ax.set_title("Training Curve")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[Plot] saved → {save_path}")


def plot_prediction(preds, labels, save_path):
    residual = labels - preds
    fig, axes = plt.subplots(2, 1, figsize=(14, 7))
    axes[0].plot(labels, label='true',  color='orange',    lw=0.8, alpha=0.8)
    axes[0].plot(preds,  label='pred',  color='steelblue', lw=0.8, alpha=0.8)
    axes[0].axhline(0, color='gray', linestyle='--', lw=0.5)
    axes[0].set_ylabel("Δ_drop")
    axes[0].set_title("Validation: Prediction vs True")
    axes[0].legend()
    axes[1].plot(residual, color='red', lw=0.6, alpha=0.7)
    axes[1].axhline(0, color='gray', linestyle='--', lw=0.8)
    axes[1].set_ylabel("Residual (true − pred)")
    axes[1].set_xlabel("Sample index")
    axes[1].set_title(f"Residual  |  "
                      f"MAE={np.mean(np.abs(residual)):.4f}  "
                      f"RMSE={np.sqrt(np.mean(residual**2)):.4f}")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[Plot] saved → {save_path}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"[Device] GPU — {torch.cuda.get_device_name(0)}")
    else:
        print("[Device] CPU")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── โหลด train/val แยกกัน ─────────────────────────────────────────────────
    X_train = np.load(os.path.join(INPUT_DIR, "X_train.npy"))
    y_train = np.load(os.path.join(INPUT_DIR, "y_train.npy"))
    X_val   = np.load(os.path.join(INPUT_DIR, "X_val.npy"))
    y_val   = np.load(os.path.join(INPUT_DIR, "y_val.npy"))

    print(f"[Load] train={X_train.shape}  val={X_val.shape}")
    print(f"       train drop [{y_train.min():.3f}, {y_train.max():.3f}]  "
          f"val drop [{y_val.min():.3f}, {y_val.max():.3f}]")

    train_loader = DataLoader(DropDataset(X_train, y_train),
                              batch_size=BATCH_SIZE, shuffle=True,
                              pin_memory=True, num_workers=0)
    val_loader   = DataLoader(DropDataset(X_val, y_val),
                              batch_size=BATCH_SIZE, shuffle=False,
                              pin_memory=True, num_workers=0)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = GRUDropCorrector(INPUT_SIZE, HIDDEN_SIZE,
                             NUM_LAYERS, DROPOUT).to(device)
    print(f"[Model] params={sum(p.numel() for p in model.parameters()):,}  "
          f"hidden={HIDDEN_SIZE}  dropout={DROPOUT}")

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.HuberLoss(delta=0.1)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5, factor=0.5, verbose=True)

    best_model_path = os.path.join(OUTPUT_DIR, "gru_model_best.pt")
    early_stopping  = EarlyStopping(PATIENCE, best_model_path)

    # ── Training loop ─────────────────────────────────────────────────────────
    train_losses, val_losses = [], []

    print(f"\n{'Epoch':>6} {'Train':>10} {'Val':>10} {'Patience':>10}")
    print("─" * 42)

    for epoch in range(1, EPOCHS + 1):
        train_loss              = train_one_epoch(model, train_loader,
                                                  optimizer, criterion, device)
        val_loss, preds, labels = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_loss)
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if epoch % 5 == 0 or epoch == 1:
            print(f"{epoch:>6}  {train_loss:>10.6f}  {val_loss:>10.6f}"
                  f"  {early_stopping.counter:>5}/{PATIENCE}")

        if early_stopping.step(val_loss, epoch, model):
            print(f"\n[Early Stop] epoch={epoch}  "
                  f"best={early_stopping.best_epoch}  "
                  f"val_loss={early_stopping.best_loss:.6f}")
            break

    best_epoch = early_stopping.best_epoch
    print(f"\n[Best] epoch={best_epoch}  val_loss={early_stopping.best_loss:.6f}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    plot_training_curve(train_losses, val_losses, best_epoch,
                        os.path.join(OUTPUT_DIR, "training_curve.png"))

    model.load_state_dict(torch.load(best_model_path, map_location=device))
    _, preds, labels = evaluate(model, val_loader, criterion, device)
    plot_prediction(preds, labels,
                    os.path.join(OUTPUT_DIR, "train_result.png"))

    mae  = np.mean(np.abs(labels - preds))
    rmse = np.sqrt(np.mean((labels - preds)**2))
    print(f"\n[Result] MAE={mae:.4f}  RMSE={rmse:.4f}")
    print(f"\n[Step 3 Done] Output → {OUTPUT_DIR}")