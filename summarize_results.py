"""Print clean Markdown summary tables for all experiments (E1-E4, Tier 0 & Tier 1)."""
import json
import os


def fmt_iqr(d):
    return f"{d['median']:.2f} ({d['q25']:.2f}–{d['q75']:.2f})"


def main():
    if os.path.exists("results/e1_metrics.json"):
        e1 = json.load(open("results/e1_metrics.json"))
        print("## E1: Model Performance")
        print("| Model | Seed | Test AUROC | Test AUPRC |")
        print("|---|---|---|---|")
        for k in ["tier0_seed0", "tier0_seed1", "tier1_seed0", "tier1_seed1"]:
            if k in e1:
                m = e1[k]
                print(f"| {k} | {m['seed']} | {m['test_auroc']:.4f} | {m['test_auprc']:.4f} |")
        print()

    if os.path.exists("results/e2_metrics.json"):
        e2 = json.load(open("results/e2_metrics.json"))
        print("## E2: Attributions (Tier 0, n=200 bound sequences)")
        print("| Metric | ISM | DeepLIFT (dinuc ref) | DeepLIFT (uniform ref) | Random |")
        print("|---|---|---|---|---|")
        ma = e2["motif_auprc"]
        da = e2["deletion_auc"]
        print(f"| Motif AUPRC | {ma['ism']:.3f} | {ma['deeplift_dinuc']:.3f} | {ma['deeplift_uniform']:.3f} | {ma['random']:.3f} |")
        print(f"| Deletion AUC (lower better) | {da['ism']:.3f} | {da['deeplift_dinuc']:.3f} | - | {da['random']:.3f} |")
        sp = e2["spearman_ism_vs_dl"]
        rs = e2["spearman_ref_dinuc_vs_uniform"]
        print(f"| Spearman vs ISM | - | {fmt_iqr(sp)} | - | - |")
        print(f"| Ref sensitivity (dinuc vs unif) | - | {fmt_iqr(rs)} | - | - |")
        print(f"| Seconds / seq | {e2['seconds_per_seq']['ism']:.4f} | {e2['seconds_per_seq']['deeplift_dinuc']:.4f} | - | - |")
        print()

    for tier in (0, 1):
        p = f"results/e3_tier{tier}_metrics.json"
        if os.path.exists(p):
            e3 = json.load(open(p))
            print(f"## E3: Counterfactuals (Tier {tier}, n={e3['n_queries']}, k={e3['k']}, window={e3['mutable_window']})")
            print("| Metric | DiCE Gradient | DiCE Genetic | Greedy |")
            print("|---|---|---|---|")
            g, n, r = e3["dice_gradient"], e3["dice_genetic"], e3["greedy"]
            print(f"| % Valid CFs | {100*g['valid_cf_rate']:.1f}% | {100*n['valid_cf_rate']:.1f}% | {100*r['valid_cf_rate']:.1f}% |")
            print(f"| Sparsity, edits (median, IQR) | {fmt_iqr(g['sparsity_edits'])} | {fmt_iqr(n['sparsity_edits'])} | {fmt_iqr(r['sparsity_edits'])} |")
            print(f"| Fraction of window rewritten | {100*g['frac_window_rewritten']:.1f}% | {100*n['frac_window_rewritten']:.1f}% | {100*r['frac_window_rewritten']:.1f}% |")
            print(f"| Proximity (1 - d_H/L) | {g['proximity']:.3f} | {n['proximity']:.3f} | {r['proximity']:.3f} |")
            print(f"| Delta GC (median) | {g['delta_gc']['median']:+.4f} | {n['delta_gc']['median']:+.4f} | {r['delta_gc']['median']:+.4f} |")
            print(f"| Diversity (pairwise Hamming) | {fmt_iqr(g['diversity_pairwise_hamming'])} | {fmt_iqr(n['diversity_pairwise_hamming'])} | {fmt_iqr(r['diversity_pairwise_hamming'])} |")
            print(f"| Motif creation rate | {100*g['motif_creation_rate']:.1f}% | {100*n['motif_creation_rate']:.1f}% | {100*r['motif_creation_rate']:.1f}% |")
            print(f"| -log10(p) drop (median) | {g['neg_log10_pval_drop']['median']:.2f} | {n['neg_log10_pval_drop']['median']:.2f} | {r['neg_log10_pval_drop']['median']:.2f} |")
            print(f"| Transferability (seed 2) | {100*g['transferability']:.1f}% | {100*n['transferability']:.1f}% | {100*r['transferability']:.1f}% |")
            print(f"| Seconds / query | {g['seconds_per_query']:.2f} | {n['seconds_per_query']:.2f} | {r['seconds_per_query']:.2f} |")
            print()

    if os.path.exists("results/e4_metrics.json"):
        e4 = json.load(open("results/e4_metrics.json"))
        print("## E4: Edit-Attribution Overlap (Precision@k)")
        print("| Method | k | ISM | DeepLIFT | Random control |")
        print("|---|---|---|---|---|")
        ov = e4["edit_attribution_overlap"]
        for m in ["dice_gradient", "dice_genetic", "greedy"]:
            for k in ["k=5", "k=10"]:
                row = ov[m][k]
                print(f"| {m} | {k} | {row['ism']:.3f} | {row['deeplift']:.3f} | {row['random_control']:.3f} |")
        print("\n## E4: Necessity & Sufficiency")
        print("| Attribution | Top-k | Necessity | Sufficiency |")
        print("|---|---|---|---|")
        ns = e4["necessity_sufficiency"]
        for a in ["ISM", "DeepLIFT"]:
            for k in ["k=5", "k=10"]:
                row = ns[a][k]
                print(f"| {a} | {k} | {100*row['necessity']:.1f}% | {100*row['sufficiency']:.1f}% |")


if __name__ == "__main__":
    main()
