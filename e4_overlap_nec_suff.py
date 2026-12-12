"""E4: Where xAI and cAI meet — edit-attribution overlap, necessity, and sufficiency."""
import json
import os
import numpy as np
import pandas as pd
import torch
import dice_ml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils import onehot, seqs_to_strings, strings_to_seqs, set_seed
from tier0_sim import simulate_tier0
from models import RegCNN
from e2_attributions import compute_ism, compute_deeplift
from e3_counterfactuals import COLS, SklearnWrapper


def edit_attribution_overlap(
    query_seqs: np.ndarray,
    cfs_dict: dict[str, np.ndarray],
    ism_scores: np.ndarray,
    dl_scores: np.ndarray,
    mutable_idx: list[int],
    ks: tuple[int, ...] = (5, 10),
    seed: int = 42,
) -> dict:
    """Compute fraction of top-k attributed positions (within editable window) that were edited."""
    rng = np.random.default_rng(seed)
    n_q = len(query_seqs)
    m_arr = np.array(mutable_idx)

    results = {}
    for method_name, cfs in cfs_dict.items():
        # cfs: (n_q, k_cf, 101)
        results[method_name] = {}
        for k in ks:
            prec_ism, prec_dl, prec_rand = [], [], []
            for i in range(n_q):
                orig = query_seqs[i]
                # Top-k positions by |attribution| within editable window
                ism_sub = np.abs(ism_scores[i, m_arr])
                dl_sub = np.abs(dl_scores[i, m_arr])
                top_ism = set(m_arr[np.argsort(-ism_sub)[:k]].tolist())
                top_dl = set(m_arr[np.argsort(-dl_sub)[:k]].tolist())
                rand_k = set(rng.choice(m_arr, size=k, replace=False).tolist())

                for j in range(cfs.shape[1]):
                    edited = set(np.where(cfs[i, j] != orig)[0].tolist())
                    prec_ism.append(len(edited & top_ism) / k)
                    prec_dl.append(len(edited & top_dl) / k)
                    prec_rand.append(len(edited & rand_k) / k)

            results[method_name][f"k={k}"] = {
                "ism": float(np.mean(prec_ism)),
                "deeplift": float(np.mean(prec_dl)),
                "random_control": float(np.mean(prec_rand)),
            }
    return results


def necessity_and_sufficiency(
    model: RegCNN,
    query_seqs: np.ndarray,
    ism_scores: np.ndarray,
    dl_scores: np.ndarray,
    mutable_idx: list[int],
    d: dice_ml.Data,
    ks: tuple[int, ...] = (5, 10),
) -> dict:
    """Measure Necessity (only S varies) and Sufficiency (S frozen, rest varies) via DiCE genetic."""
    m_gen = dice_ml.Model(model=SklearnWrapper(model), backend="sklearn")
    exp_gen = dice_ml.Dice(d, m_gen, method="genetic")
    query_df_all = pd.DataFrame([list(s) for s in seqs_to_strings(query_seqs)], columns=COLS)
    m_arr = np.array(mutable_idx)
    n_q = len(query_seqs)

    def _can_flip(i: int, vary_cols: list[str]) -> bool:
        if len(vary_cols) == 0:
            return False
        try:
            res = exp_gen.generate_counterfactuals(
                query_df_all.iloc[[i]], total_CFs=1, desired_class=1,
                features_to_vary=vary_cols, proximity_weight=0.0,
            )
            cf_df = res.cf_examples_list[0].final_cfs_df[COLS]
            cf_seq = strings_to_seqs(["".join(cf_df.values[0])])
            p = float(model.predict_proba_numpy(onehot(cf_seq))[0])
            return p >= 0.5
        except Exception:
            return False

    out = {}
    for attr_name, scores in [("ISM", ism_scores), ("DeepLIFT", dl_scores)]:
        out[attr_name] = {}
        for k in ks:
            nec_hits = 0
            suf_destroyed = 0
            for i in range(n_q):
                sub = np.abs(scores[i, m_arr])
                S = set(m_arr[np.argsort(-sub)[:k]].tolist())
                S_cols = [f"p{p:03d}" for p in sorted(S)]
                rest_cols = [f"p{p:03d}" for p in mutable_idx if p not in S]

                if _can_flip(i, S_cols):
                    nec_hits += 1
                if not _can_flip(i, rest_cols):
                    suf_destroyed += 1

            out[attr_name][f"k={k}"] = {
                "necessity": nec_hits / n_q,
                "sufficiency": suf_destroyed / n_q,
            }
            print(f"  [E4 {attr_name} top-{k}] Necessity={nec_hits/n_q:.3f}, Sufficiency={suf_destroyed/n_q:.3f}")
    return out


def plot_e4(overlap: dict, nec_suf: dict, out_path: str) -> None:
    """Plot E4 edit-attribution precision@5 and necessity/sufficiency."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    # Left: Precision@5
    methods = ["dice_gradient", "dice_genetic", "greedy"]
    labels = ["DiCE Gradient", "DiCE Genetic", "Greedy"]
    x = np.arange(len(methods))
    w = 0.25
    ism_vals = [overlap[m]["k=5"]["ism"] for m in methods]
    dl_vals = [overlap[m]["k=5"]["deeplift"] for m in methods]
    rand_vals = [overlap[m]["k=5"]["random_control"] for m in methods]

    axes[0].bar(x - w, ism_vals, width=w, label="Top-5 ISM")
    axes[0].bar(x, dl_vals, width=w, label="Top-5 DeepLIFT")
    axes[0].bar(x + w, rand_vals, width=w, label="Random control", color="gray")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Precision@5")
    axes[0].set_title("E4: Edit–Attribution Overlap (k=5)")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.3)

    # Right: Necessity & Sufficiency
    cats = ["ISM\ntop-5", "ISM\ntop-10", "DeepLIFT\ntop-5", "DeepLIFT\ntop-10"]
    nec_vals = [
        nec_suf["ISM"]["k=5"]["necessity"],
        nec_suf["ISM"]["k=10"]["necessity"],
        nec_suf["DeepLIFT"]["k=5"]["necessity"],
        nec_suf["DeepLIFT"]["k=10"]["necessity"],
    ]
    suf_vals = [
        nec_suf["ISM"]["k=5"]["sufficiency"],
        nec_suf["ISM"]["k=10"]["sufficiency"],
        nec_suf["DeepLIFT"]["k=5"]["sufficiency"],
        nec_suf["DeepLIFT"]["k=10"]["sufficiency"],
    ]
    x2 = np.arange(len(cats))
    axes[1].bar(x2 - 0.18, nec_vals, width=0.35, label="Necessity (only S varies)")
    axes[1].bar(x2 + 0.18, suf_vals, width=0.35, label="Sufficiency (freezing S destroys CF)")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(cats)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Fraction of queries")
    axes[1].set_title("E4: Necessity & Sufficiency (Vlontzou et al.)")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    os.makedirs("results", exist_ok=True)
    set_seed(42)

    d0 = simulate_tier0(n_total=10000, L=101, seed=42)
    X_tr, _, _ = d0["train"]

    model = RegCNN()
    model.load_state_dict(torch.load("results/tier0_seed0.pt", weights_only=True))
    model.eval()

    cfs_data = np.load("results/e3_tier0_cfs.npz")
    query_seqs = cfs_data["query_seqs"]
    cfs_dict = {
        "dice_gradient": cfs_data["cfs_gradient"],
        "dice_genetic": cfs_data["cfs_genetic"],
        "greedy": cfs_data["cfs_greedy"],
    }

    # Compute ISM & DeepLIFT on the 30 query sequences
    ism_scores, _ = compute_ism(model, query_seqs)
    dl_scores, _ = compute_deeplift(model, query_seqs, ref_mode="dinuc", n_shuffles=10, seed=42)

    with open("results/e3_tier0_metrics.json", "r", encoding="utf-8") as f:
        e3_meta = json.load(f)
    m_start, m_end = e3_meta.get("mutable_window", [40, 61])
    mutable_idx = list(range(m_start, m_end))
    overlap = edit_attribution_overlap(query_seqs, cfs_dict, ism_scores, dl_scores, mutable_idx, ks=(5, 10))

    # Build DiCE Data object for necessity/sufficiency
    ref_seqs = X_tr[:1000]
    ref_labels = (model.predict_proba_numpy(onehot(ref_seqs)) >= 0.5).astype(int)
    df_ref = pd.DataFrame([list(s) for s in seqs_to_strings(ref_seqs)], columns=COLS)
    df_ref["bound"] = ref_labels
    d = dice_ml.Data(dataframe=df_ref, continuous_features=[], outcome_name="bound")

    print("Running E4 necessity & sufficiency...")
    nec_suf = necessity_and_sufficiency(model, query_seqs, ism_scores, dl_scores, mutable_idx, d, ks=(5, 10))

    out = {"edit_attribution_overlap": overlap, "necessity_sufficiency": nec_suf}
    with open("results/e4_metrics.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    plot_e4(overlap, nec_suf, "results/fig_e4_overlap_nec_suf.png")
    print("Saved E4 metrics and figure to results/.")


if __name__ == "__main__":
    main()
