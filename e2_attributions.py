"""E2: Nucleotide-level attributions (ISM vs DeepLIFT) on Tier 0."""
import json
import os
import time
import numpy as np
import torch
from captum.attr import DeepLift
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import logomaker
import pandas as pd

from utils import ALPHABET, onehot, dinuc_shuffle, dinuc_shuffle_onehot_ref, set_seed
from tier0_sim import simulate_tier0
from models import RegCNN


def compute_ism(model: RegCNN, seqs: np.ndarray, batch_size: int = 1024) -> tuple[np.ndarray, float]:
    """Compute per-position ISM attribution (P(orig) - mean(P(3 muts))).

    Returns (scores (N, L), seconds_per_seq).
    """
    model.eval()
    n, L = seqs.shape
    X_oh = onehot(seqs)
    t0 = time.perf_counter()
    orig_probs = model.predict_proba_numpy(X_oh)  # (N,)

    scores = np.zeros((n, L), dtype=np.float32)
    with torch.no_grad():
        for i in range(n):
            # Build all 3*L single-base mutants for sequence i
            muts = np.repeat(X_oh[i:i + 1], 3 * L, axis=0)  # (303, 4, L)
            idx = 0
            for pos in range(L):
                orig_b = int(seqs[i, pos])
                for b in range(4):
                    if b != orig_b:
                        muts[idx, :, pos] = 0.0
                        muts[idx, b, pos] = 1.0
                        idx += 1
            mut_probs = torch.sigmoid(model(torch.from_numpy(muts))).squeeze(-1).cpu().numpy()
            mut_probs = mut_probs.reshape(L, 3)
            scores[i] = orig_probs[i] - mut_probs.mean(axis=1)

    elapsed = time.perf_counter() - t0
    return scores, elapsed / n


def compute_deeplift(
    model: RegCNN,
    seqs: np.ndarray,
    ref_mode: str = "dinuc",
    n_shuffles: int = 10,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Compute per-position DeepLIFT attributions via Captum.

    ref_mode: 'dinuc' (avg of 10 dinuc shuffles per seq) or 'uniform' (0.25 everywhere).
    Returns (scores (N, L), seconds_per_seq).
    """
    model.eval()
    dl = DeepLift(model)
    n, L = seqs.shape
    X_oh = onehot(seqs)
    scores = np.zeros((n, L), dtype=np.float32)

    if ref_mode == "uniform":
        refs = np.full_like(X_oh, 0.25)
    elif ref_mode == "dinuc":
        refs = np.stack(
            [dinuc_shuffle_onehot_ref(seqs[i], n_shuffles=n_shuffles, seed=seed + i) for i in range(n)],
            axis=0,
        )
    else:
        raise ValueError(f"Unknown ref_mode: {ref_mode}")

    t0 = time.perf_counter()
    for i in range(0, n, 32):
        xb = torch.from_numpy(X_oh[i:i + 32]).requires_grad_(True)
        rb = torch.from_numpy(refs[i:i + 32])
        attr = dl.attribute(xb, baselines=rb, target=0).detach().numpy()
        # Project onto observed bases
        scores[i:i + 32] = (attr * X_oh[i:i + 32]).sum(axis=1)
    elapsed = time.perf_counter() - t0
    return scores, elapsed / n


def deletion_curve(
    model: RegCNN,
    seqs: np.ndarray,
    scores: np.ndarray,
    fracs: np.ndarray,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Replace top k% positions by score with dinuc-shuffled bases and measure mean P(bound)."""
    rng = np.random.default_rng(seed)
    n, L = seqs.shape
    shuf_seqs = np.stack([dinuc_shuffle(seqs[i], rng) for i in range(n)], axis=0)
    order = np.argsort(-scores, axis=1)  # descending importance

    means = []
    for f in fracs:
        k = int(round(f * L))
        perturbed = seqs.copy()
        if k > 0:
            for i in range(n):
                pos = order[i, :k]
                perturbed[i, pos] = shuf_seqs[i, pos]
        probs = model.predict_proba_numpy(onehot(perturbed))
        means.append(float(probs.mean()))
    means = np.array(means)
    auc = float(np.trapezoid(means, fracs))
    return means, auc


def plot_deletion_and_logo(
    fracs,
    ism_curve,
    dl_curve,
    rand_curve,
    seq_idx: int,
    seq: np.ndarray,
    mask: np.ndarray,
    dl_score: np.ndarray,
    out_del: str,
    out_logo: str,
) -> None:
    """Save deletion curve figure and attribution-scaled sequence logo figure."""
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    ax.plot(fracs * 100, ism_curve, marker="o", lw=2, label="ISM")
    ax.plot(fracs * 100, dl_curve, marker="s", lw=2, label="DeepLIFT (dinuc ref)")
    ax.plot(fracs * 100, rand_curve, marker="^", lw=1.5, ls="--", color="gray", label="Random control")
    ax.set_xlabel("Top-attributed positions replaced (%)")
    ax.set_ylabel("Mean predicted P(bound)")
    ax.set_title("E2: Deletion Curve on Tier 0 Bound Sequences")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_del, dpi=200)
    plt.close(fig)

    # Sequence logo scaled by DeepLIFT attribution
    oh = onehot(seq[None, :])[0]  # (4, 101)
    logo_mat = (oh * dl_score[None, :]).T  # (101, 4)
    df_logo = pd.DataFrame(logo_mat, columns=list(ALPHABET))

    fig, ax = plt.subplots(figsize=(12, 2.8))
    logomaker.Logo(df_logo, ax=ax)
    # Mark ground-truth motif positions underneath
    true_pos = np.where(mask == 1)[0]
    if len(true_pos) > 0:
        ymin, ymax = ax.get_ylim()
        span_y = ymin - 0.08 * (ymax - ymin)
        ax.scatter(true_pos, np.full_like(true_pos, span_y, dtype=float), marker="^", color="crimson", s=35, label="True GATA1 motif")
        ax.set_ylim(ymin - 0.16 * (ymax - ymin), ymax)
        ax.legend(loc="upper right", fontsize=8.5)
    ax.set_xlabel("Position (bp)")
    ax.set_ylabel("DeepLIFT attribution")
    ax.set_title(f"E2: Tier 0 Test Sequence #{seq_idx} Attribution Logo with Ground-Truth Motif")
    fig.tight_layout()
    fig.savefig(out_logo, dpi=200)
    plt.close(fig)


def main():
    os.makedirs("results", exist_ok=True)
    set_seed(42)

    data = simulate_tier0(n_total=10000, L=101, seed=42)
    X_te, y_te, M_te = data["test"]

    # Use first 200 bound (positive) test sequences (non-cherry-picked)
    pos_idx = np.where(y_te == 1.0)[0][:200]
    seqs = X_te[pos_idx]
    masks = M_te[pos_idx]

    model = RegCNN()
    model.load_state_dict(torch.load("results/tier0_seed0.pt", weights_only=True))
    model.eval()

    ism_scores, ism_sec = compute_ism(model, seqs)
    dl_dinuc, dl_sec = compute_deeplift(model, seqs, ref_mode="dinuc", n_shuffles=10, seed=42)
    dl_unif, _ = compute_deeplift(model, seqs, ref_mode="uniform")

    # 1. Ground-truth Motif AUPRC (|attribution| vs ground-truth mask)
    rng = np.random.default_rng(42)
    rand_scores = rng.random(seqs.shape)
    auprc_ism = float(average_precision_score(masks.ravel(), np.abs(ism_scores).ravel()))
    auprc_dl = float(average_precision_score(masks.ravel(), np.abs(dl_dinuc).ravel()))
    auprc_dl_unif = float(average_precision_score(masks.ravel(), np.abs(dl_unif).ravel()))
    auprc_rand = float(average_precision_score(masks.ravel(), rand_scores.ravel()))

    # 2. Per-sequence Spearman correlation (DeepLIFT vs ISM)
    spearman_ism_dl = np.array([spearmanr(ism_scores[i], dl_dinuc[i]).statistic for i in range(len(seqs))])
    # 4. Reference sensitivity (dinuc vs uniform)
    spearman_ref = np.array([spearmanr(dl_dinuc[i], dl_unif[i]).statistic for i in range(len(seqs))])

    # 3. Deletion curve
    fracs = np.array([0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.80, 1.00])
    c_ism, auc_ism = deletion_curve(model, seqs, ism_scores, fracs, seed=100)
    c_dl, auc_dl = deletion_curve(model, seqs, dl_dinuc, fracs, seed=100)
    c_rand, auc_rand = deletion_curve(model, seqs, rand_scores, fracs, seed=100)

    metrics = {
        "n_sequences": int(len(seqs)),
        "motif_auprc": {
            "ism": auprc_ism,
            "deeplift_dinuc": auprc_dl,
            "deeplift_uniform": auprc_dl_unif,
            "random": auprc_rand,
        },
        "deletion_auc": {
            "ism": auc_ism,
            "deeplift_dinuc": auc_dl,
            "random": auc_rand,
        },
        "spearman_ism_vs_dl": {
            "median": float(np.median(spearman_ism_dl)),
            "q25": float(np.percentile(spearman_ism_dl, 25)),
            "q75": float(np.percentile(spearman_ism_dl, 75)),
        },
        "spearman_ref_dinuc_vs_uniform": {
            "median": float(np.median(spearman_ref)),
            "q25": float(np.percentile(spearman_ref, 25)),
            "q75": float(np.percentile(spearman_ref, 75)),
        },
        "seconds_per_seq": {
            "ism": ism_sec,
            "deeplift_dinuc": dl_sec,
        },
    }

    with open("results/e2_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    np.savez(
        "results/e2_attributions.npz",
        pos_idx=pos_idx,
        seqs=seqs,
        masks=masks,
        ism_scores=ism_scores,
        dl_dinuc=dl_dinuc,
        dl_unif=dl_unif,
    )

    plot_deletion_and_logo(
        fracs, c_ism, c_dl, c_rand,
        seq_idx=int(pos_idx[0]),
        seq=seqs[0],
        mask=masks[0],
        dl_score=dl_dinuc[0],
        out_del="results/fig_e2_deletion.png",
        out_logo="results/fig_e2_logo.png",
    )

    print("=== E2 Summary (Tier 0, n=200 bound sequences) ===")
    print(f"Motif AUPRC: ISM={auprc_ism:.3f} | DeepLIFT(dinuc)={auprc_dl:.3f} | DeepLIFT(unif)={auprc_dl_unif:.3f} | Random={auprc_rand:.3f}")
    print(f"Deletion AUC (lower better): ISM={auc_ism:.3f} | DeepLIFT={auc_dl:.3f} | Random={auc_rand:.3f}")
    print(f"Spearman (ISM vs DeepLIFT): median={metrics['spearman_ism_vs_dl']['median']:.3f} "
          f"(IQR {metrics['spearman_ism_vs_dl']['q25']:.3f} to {metrics['spearman_ism_vs_dl']['q75']:.3f})")
    print(f"Ref sensitivity (dinuc vs uniform): median={metrics['spearman_ref_dinuc_vs_uniform']['median']:.3f} "
          f"(IQR {metrics['spearman_ref_dinuc_vs_uniform']['q25']:.3f} to {metrics['spearman_ref_dinuc_vs_uniform']['q75']:.3f})")
    print(f"Time/seq: ISM={ism_sec:.4f}s | DeepLIFT={dl_sec:.4f}s")


if __name__ == "__main__":
    main()
