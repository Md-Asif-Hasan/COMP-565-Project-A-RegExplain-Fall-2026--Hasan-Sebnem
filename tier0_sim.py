"""Tier 0 GATA1 simulation and motif/ceiling verification (Section 3)."""
import argparse
import numpy as np
from sklearn.metrics import roc_auc_score
from utils import ALPHABET

# 7-position GATA1 PFM (rows in ACGT order, consensus TGATAAG), ~8.5 bits IC
GATA1_PFM = np.array([
    [0.10, 0.05, 0.05, 0.80],  # T/W
    [0.03, 0.03, 0.91, 0.03],  # G
    [0.91, 0.03, 0.03, 0.03],  # A
    [0.03, 0.03, 0.03, 0.91],  # T
    [0.91, 0.03, 0.03, 0.03],  # A
    [0.88, 0.04, 0.04, 0.04],  # A
    [0.05, 0.05, 0.85, 0.05],  # G
], dtype=np.float64)

BG_PROBS = np.array([0.3, 0.2, 0.2, 0.3], dtype=np.float64)


def motif_information_content(pfm: np.ndarray = GATA1_PFM, bg: np.ndarray = BG_PROBS) -> float:
    """Compute sum(P * log2(P / bg)) in bits."""
    return float(np.sum(pfm * np.log2(pfm / bg[None, :])))


def pwm_scan_max(seqs: np.ndarray, pfm: np.ndarray = GATA1_PFM, bg: np.ndarray = BG_PROBS) -> np.ndarray:
    """Score every w-mer window on forward strand with log2(P/bg) and return per-seq max."""
    log_odds = np.log2(pfm / bg[None, :])  # (w, 4)
    w = pfm.shape[0]
    n, L = seqs.shape
    scores = np.full(n, -np.inf, dtype=np.float64)
    for start in range(L - w + 1):
        window = seqs[:, start:start + w]  # (n, w)
        win_score = log_odds[np.arange(w)[None, :], window].sum(axis=1)
        scores = np.maximum(scores, win_score)
    return scores


def simulate_tier0(
    n_total: int = 10000,
    L: int = 101,
    seed: int = 42,
    pfm: np.ndarray = GATA1_PFM,
    bg: np.ndarray = BG_PROBS,
):
    """Generate Tier 0 dataset with train/val/test splits (70/15/15).

    Half the sequences have 1-3 non-overlapping GATA1 motif instances embedded;
    half are pure background. Returns dict with 'train', 'val', 'test' tuples
    (seqs int8, y float32, masks uint8).
    """
    rng = np.random.default_rng(seed)
    w = pfm.shape[0]
    n_pos = n_total // 2
    n_neg = n_total - n_pos

    seqs = rng.choice(4, size=(n_total, L), p=bg).astype(np.int8)
    y = np.zeros(n_total, dtype=np.float32)
    masks = np.zeros((n_total, L), dtype=np.uint8)

    # First n_pos are positives, then shuffle order
    for i in range(n_pos):
        y[i] = 1.0
        k_instances = int(rng.integers(1, 4))  # 1, 2, or 3
        placed = []
        attempts = 0
        while len(placed) < k_instances and attempts < 200:
            attempts += 1
            pos = int(rng.integers(0, L - w + 1))
            if all(abs(pos - p) >= w for p in placed):
                placed.append(pos)
                # Sample motif instance from PFM
                for offset in range(w):
                    seqs[i, pos + offset] = int(rng.choice(4, p=pfm[offset]))
                masks[i, pos:pos + w] = 1

    # Shuffle dataset while keeping stratified split
    pos_idx = np.arange(n_pos)
    neg_idx = np.arange(n_pos, n_total)
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)

    n_tr_p = int(0.70 * n_pos)
    n_va_p = int(0.15 * n_pos)
    n_tr_n = int(0.70 * n_neg)
    n_va_n = int(0.15 * n_neg)

    def _gather(p_slice, n_slice):
        idx = np.concatenate([p_slice, n_slice])
        rng.shuffle(idx)
        return seqs[idx], y[idx], masks[idx]

    train = _gather(pos_idx[:n_tr_p], neg_idx[:n_tr_n])
    val = _gather(pos_idx[n_tr_p:n_tr_p + n_va_p], neg_idx[n_tr_n:n_tr_n + n_va_n])
    test = _gather(pos_idx[n_tr_p + n_va_p:], neg_idx[n_tr_n + n_va_n:])
    return {"train": train, "val": val, "test": test}


def write_gata1_meme(path: str = "tier0_GATA1.meme", pfm: np.ndarray = GATA1_PFM, bg: np.ndarray = BG_PROBS) -> None:
    """Write the Tier 0 GATA1 PFM in MEME v4 format for memelite.fimo."""
    with open(path, "w", encoding="utf-8") as f:
        f.write("MEME version 4\n\n")
        f.write("ALPHABET= ACGT\n\n")
        f.write("strands: + -\n\n")
        f.write("Background letter frequencies\n")
        f.write(f"A {bg[0]:.2f} C {bg[1]:.2f} G {bg[2]:.2f} T {bg[3]:.2f}\n\n")
        f.write("MOTIF GATA1_SIM GATA1\n")
        f.write(f"letter-probability matrix: alength= 4 w= {pfm.shape[0]} nsites= 100 E= 0\n")
        for row in pfm:
            f.write(" ".join(f"{p:9.6f}" for p in row) + "\n")


def verify_tier0(seed: int = 42) -> dict:
    """Verify motif information content and PWM-scan AUROC ceiling."""
    ic = motif_information_content()
    data = simulate_tier0(n_total=10000, L=101, seed=seed)
    X_te, y_te, _ = data["test"]
    pwm_scores = pwm_scan_max(X_te)
    ceiling_auroc = float(roc_auc_score(y_te, pwm_scores))
    return {"ic_bits": ic, "ceiling_auroc": ceiling_auroc, "n_test": len(y_te)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--meme-out", type=str, default="tier0_GATA1.meme")
    args = parser.parse_args()
    res = verify_tier0(seed=args.seed)
    write_gata1_meme(args.meme_out)
    print(f"GATA1 Motif IC: {res['ic_bits']:.3f} bits (expected ~8.5)")
    print(f"PWM-scan ceiling AUROC (test, n={res['n_test']}): {res['ceiling_auroc']:.4f} (expected > 0.90)")
    print(f"Wrote MEME file to {args.meme_out}")
