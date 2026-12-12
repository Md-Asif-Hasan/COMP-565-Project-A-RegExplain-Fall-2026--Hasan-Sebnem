"""Optional Extension (Section 8): Ledidi vs DiCE Gradient on Tier 0."""
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
from ledidi import ledidi

from utils import onehot, set_seed
from models import RegCNN
from e3_counterfactuals import score_counterfactuals, format_alignment


def main():
    os.makedirs("results", exist_ok=True)
    torch.set_num_threads(1)
    set_seed(42)

    model1 = RegCNN()
    model1.load_state_dict(torch.load("results/tier0_seed0.pt", weights_only=True))
    model1.eval()

    model2 = RegCNN()
    model2.load_state_dict(torch.load("results/tier0_seed1.pt", weights_only=True))
    model2.eval()

    cfs_data = np.load("results/e3_tier0_cfs.npz")
    query_seqs = cfs_data["query_seqs"]
    n_q = len(query_seqs)

    with open("results/e3_tier0_metrics.json", "r", encoding="utf-8") as f:
        m_start, m_end = json.load(f).get("mutable_window", [40, 61])

    # input_mask: True = frozen, False = editable
    input_mask = torch.ones(101, dtype=torch.bool)
    input_mask[m_start:m_end] = False

    # Use sigmoid probability target y_bar = 0.95 with BCELoss or logits with BCEWithLogitsLoss
    # RegCNN returns logits; target logit ~3.0 (~P=0.95) with MSELoss or y_bar=1.0 with BCEWithLogitsLoss
    y_bar = torch.tensor([[1.0]], dtype=torch.float32)
    out_loss = nn.BCEWithLogitsLoss()

    cfs_ledidi = []
    t0 = time.perf_counter()
    for i in range(n_q):
        X_i = torch.from_numpy(onehot(query_seqs[i:i + 1]))  # (1, 4, 101)
        cands = []
        for s in range(4):
            X_hat = ledidi(
                model1,
                X_i,
                y_bar,
                n_repeats=1,
                n_samples=1,
                device="cpu",
                random_state=100 * i + s,
                l=0.1,
                max_iter=500,
                early_stopping_iter=50,
                lr=1.0,
                input_mask=input_mask,
                output_loss=out_loss,
                verbose=False,
            )
            # X_hat: (1, 4, 101) hard one-hot
            seq_hat = X_hat[0].argmax(dim=0).cpu().numpy().astype(np.int8)
            cands.append(seq_hat)
        cfs_ledidi.append(cands)
        if (i + 1) % 10 == 0:
            print(f"[Ledidi Tier 0] {i + 1}/{n_q} queries done ({(time.perf_counter() - t0)/(i + 1):.2f}s/q)")

    t_per_q = (time.perf_counter() - t0) / n_q
    metrics = score_counterfactuals(
        query_seqs, cfs_ledidi, model1, model2, "tier0_GATA1.meme", mutable_len=(m_end - m_start)
    )
    metrics["seconds_per_query"] = t_per_q

    with open("results/ext_ledidi_tier0.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    with open("results/ext_ledidi_alignments.txt", "w", encoding="utf-8") as f:
        for q_i in range(min(3, n_q)):
            f.write(f"=== Query #{q_i} (Ledidi) ===\n")
            f.write(format_alignment(query_seqs[q_i], cfs_ledidi[q_i][0], "tier0_GATA1.meme", model1, model2, q_i) + "\n\n")

    print("=== Optional Extension: Ledidi on Tier 0 ===")
    print(f"Valid CFs: {100*metrics['valid_cf_rate']:.1f}% | "
          f"Edits: {metrics['sparsity_edits']['median']:.1f} ({metrics['sparsity_edits']['q25']:.1f}-{metrics['sparsity_edits']['q75']:.1f}) | "
          f"Diversity: {metrics['diversity_pairwise_hamming']['median']:.2f} | "
          f"Motif creation: {100*metrics['motif_creation_rate']:.1f}% | "
          f"Transferability: {100*metrics['transferability']:.1f}% | "
          f"Time/q: {t_per_q:.2f}s")


if __name__ == "__main__":
    main()
