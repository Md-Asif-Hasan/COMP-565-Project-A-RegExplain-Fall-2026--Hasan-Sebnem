"""E1: Train and characterize the 1D CNN on Tier 0 (two seeds) and Tier 1 (two seeds)."""
import json
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.calibration import calibration_curve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import logomaker
import pandas as pd

from utils import set_seed, onehot
from tier0_sim import simulate_tier0, verify_tier0, write_gata1_meme
from tier1_loader import load_tier1
from models import RegCNN


def train_one_model(
    train_data,
    val_data,
    test_data,
    seed: int = 42,
    epochs: int = 25,
    batch_size: int = 128,
    lr: float = 1e-3,
):
    """Train RegCNN with early stopping on val AUROC; return (model, metrics_dict)."""
    set_seed(seed)
    X_tr, y_tr = train_data[0], train_data[1]
    X_va, y_va = val_data[0], val_data[1]
    X_te, y_te = test_data[0], test_data[1]

    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(onehot(X_tr)), torch.from_numpy(y_tr)),
        batch_size=batch_size,
        shuffle=True,
    )
    X_va_oh = onehot(X_va)
    X_te_oh = onehot(X_te)

    model = RegCNN()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()

    best_val_auc = -1.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in tr_loader:
            opt.zero_grad()
            logits = model(xb).squeeze(-1)
            loss = criterion(logits, yb)
            loss.backward()
            opt.step()

        va_probs = model.predict_proba_numpy(X_va_oh)
        va_auc = float(roc_auc_score(y_va, va_probs))
        if va_auc > best_val_auc:
            best_val_auc = va_auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    te_probs = model.predict_proba_numpy(X_te_oh)
    te_auroc = float(roc_auc_score(y_te, te_probs))
    te_auprc = float(average_precision_score(y_te, te_probs))
    prob_true, prob_pred = calibration_curve(y_te, te_probs, n_bins=10, strategy="uniform")

    metrics = {
        "seed": seed,
        "best_val_auroc": best_val_auc,
        "test_auroc": te_auroc,
        "test_auprc": te_auprc,
        "calib_prob_true": prob_true.tolist(),
        "calib_prob_pred": prob_pred.tolist(),
    }
    return model, metrics


def plot_calibration(all_metrics: dict, out_path: str) -> None:
    """Plot calibration curves for Tier 0 (2 seeds) and Tier 1 (seed 0)."""
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")

    entries = [
        ("tier0_seed0", "Tier 0 (seed 42)"),
        ("tier0_seed1", "Tier 0 (seed 123)"),
        ("tier1_seed0", "Tier 1 CTCF (seed 42)"),
    ]
    for key, label in entries:
        m = all_metrics[key]
        ax.plot(
            m["calib_prob_pred"],
            m["calib_prob_true"],
            marker="o",
            lw=1.8,
            label=f"{label} (AUROC={m['test_auroc']:.3f})",
        )

    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title("E1: Held-out Test Calibration Curves")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_top_filters(model: RegCNN, title: str, out_path: str, n_filters: int = 8) -> None:
    """Visualize top first-layer Conv1d filters as information-content logos."""
    # weights: (64, 4, 15)
    w = model.conv1.weight.detach().cpu().numpy()
    # Rank filters by L2 norm / variance (most informative)
    norms = np.linalg.norm(w, axis=(1, 2))
    top_idx = np.argsort(norms)[::-1][:n_filters]

    fig, axes = plt.subplots(n_filters // 2, 2, figsize=(10, 1.8 * (n_filters // 2)))
    axes = axes.ravel()
    for ax_i, filt_idx in enumerate(top_idx):
        # Convert filter weights to probability-like PWM via softmax(beta * w)
        filt = w[filt_idx]  # (4, 15)
        scaled = filt * 3.0
        scaled = scaled - scaled.max(axis=0, keepdims=True)
        probs = np.exp(scaled)
        probs = probs / probs.sum(axis=0, keepdims=True)
        # Information content per position: 2 + sum(p * log2(p))
        ic = 2.0 + np.sum(probs * np.log2(np.clip(probs, 1e-9, 1.0)), axis=0)
        ic_mat = (probs * ic[None, :]).T  # (15, 4)
        df_logo = pd.DataFrame(ic_mat, columns=["A", "C", "G", "T"])
        logomaker.Logo(df_logo, ax=axes[ax_i])
        axes[ax_i].set_ylim(0, 2.0)
        axes[ax_i].set_title(f"Filter #{filt_idx} (norm={norms[filt_idx]:.2f})", fontsize=9)
        axes[ax_i].set_ylabel("bits", fontsize=8)

    fig.suptitle(title, fontsize=11, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs("results", exist_ok=True)
    write_gata1_meme("tier0_GATA1.meme")
    t0_check = verify_tier0(seed=42)
    print(f"[Tier 0 check] IC={t0_check['ic_bits']:.3f} bits, PWM ceiling AUROC={t0_check['ceiling_auroc']:.4f}")

    all_metrics = {"tier0_check": t0_check}

    # Tier 0 Seed 0 (data seed=42, train seed=42)
    t0_d0 = simulate_tier0(n_total=10000, L=101, seed=42)
    m_t0_0, met_t0_0 = train_one_model(t0_d0["train"], t0_d0["val"], t0_d0["test"], seed=42)
    torch.save(m_t0_0.state_dict(), "results/tier0_seed0.pt")
    all_metrics["tier0_seed0"] = met_t0_0
    print(f"[E1 Tier 0 seed 42]  AUROC={met_t0_0['test_auroc']:.4f}, AUPRC={met_t0_0['test_auprc']:.4f}")

    # Tier 0 Seed 1 (independent simulation seed=123, train seed=123)
    t0_d1 = simulate_tier0(n_total=10000, L=101, seed=123)
    m_t0_1, met_t0_1 = train_one_model(t0_d1["train"], t0_d1["val"], t0_d1["test"], seed=123)
    torch.save(m_t0_1.state_dict(), "results/tier0_seed1.pt")
    all_metrics["tier0_seed1"] = met_t0_1
    print(f"[E1 Tier 0 seed 123] AUROC={met_t0_1['test_auroc']:.4f}, AUPRC={met_t0_1['test_auprc']:.4f}")

    # Tier 1 CTCF K562 (two seeds for transferability check)
    tr1, va1, te1 = load_tier1("tier1_CTCF_K562.npz")
    m_t1_0, met_t1_0 = train_one_model(tr1, va1, te1, seed=42, epochs=20)
    torch.save(m_t1_0.state_dict(), "results/tier1_seed0.pt")
    all_metrics["tier1_seed0"] = met_t1_0
    print(f"[E1 Tier 1 seed 42]  AUROC={met_t1_0['test_auroc']:.4f}, AUPRC={met_t1_0['test_auprc']:.4f}")

    m_t1_1, met_t1_1 = train_one_model(tr1, va1, te1, seed=123, epochs=20)
    torch.save(m_t1_1.state_dict(), "results/tier1_seed1.pt")
    all_metrics["tier1_seed1"] = met_t1_1
    print(f"[E1 Tier 1 seed 123] AUROC={met_t1_1['test_auroc']:.4f}, AUPRC={met_t1_1['test_auprc']:.4f}")

    with open("results/e1_metrics.json", "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)

    plot_calibration(all_metrics, "results/fig_e1_calibration.png")
    plot_top_filters(m_t0_0, "E1: Tier 0 (GATA1) Top Layer-1 Filters", "results/fig_e1_filters_tier0.png")
    plot_top_filters(m_t1_0, "E1: Tier 1 (CTCF) Top Layer-1 Filters", "results/fig_e1_filters_tier1.png")
    print("Saved E1 checkpoints, metrics, and figures to results/.")


if __name__ == "__main__":
    main()
