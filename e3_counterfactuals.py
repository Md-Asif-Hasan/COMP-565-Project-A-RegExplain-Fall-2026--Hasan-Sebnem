"""E3: Counterfactual sequences (DiCE gradient, DiCE genetic, Greedy) on Tier 0 & Tier 1."""
import argparse
import json
import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import dice_ml
from dice_ml.utils.helpers import DataTransfomer
from memelite import fimo

from utils import ALPHABET, BASE_TO_IDX, onehot, seqs_to_strings, strings_to_seqs, gc_content, set_seed
from tier0_sim import simulate_tier0
from tier1_loader import load_tier1
from models import RegCNN

COLS = [f"p{i:03d}" for i in range(101)]


class FlatWrapper(nn.Module):
    """Wrap RegCNN for DiCE PyTorch gradient method (Section 6)."""

    def __init__(self, cnn: nn.Module, enc: list[str]):
        super().__init__()
        self.cnn = cnn
        idx = {}
        for j, c in enumerate(enc):
            pos, base = c.rsplit("_", 1)
            idx[(int(pos[1:]), ALPHABET.index(base))] = j
        perm = np.array([[idx[(p, b)] for p in range(101)] for b in range(4)])
        self.register_buffer("perm", torch.tensor(perm.ravel(), dtype=torch.long))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        squeeze = (x.dim() == 1)
        if squeeze:
            x = x.unsqueeze(0)
        z = x[:, self.perm].reshape(-1, 4, 101)
        out = torch.sigmoid(self.cnn(z)).reshape(-1, 1)
        return out[0] if squeeze else out


class SklearnWrapper:
    """Wrap RegCNN for DiCE sklearn genetic method."""

    def __init__(self, cnn: RegCNN):
        self.cnn = cnn
        self.cnn.eval()

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        if isinstance(df, pd.DataFrame):
            arr = df[COLS].values
        else:
            arr = np.asarray(df)
        seqs = np.array([[BASE_TO_IDX[c] for c in row] for row in arr], dtype=np.int8)
        p1 = self.cnn.predict_proba_numpy(onehot(seqs))
        return np.stack([1.0 - p1, p1], axis=1)


def greedy_counterfactuals(
    model: RegCNN,
    seq: np.ndarray,
    mutable_idx: list[int],
    k: int = 4,
    max_edits: int = 41,
) -> list[np.ndarray]:
    """Generate k unique greedy counterfactuals by forbidding prior 1st-step positions."""
    cfs = []
    forbidden_pos = set()

    for _ in range(k):
        cur = seq.copy()
        cur_prob = float(model.predict_proba_numpy(onehot(cur[None, :]))[0])
        step = 0
        while cur_prob < 0.5 and step < max_edits:
            # Evaluate all single-base substitutions in mutable_idx
            cands = []
            moves = []
            for pos in mutable_idx:
                if step == 0 and pos in forbidden_pos:
                    continue
                orig_b = int(cur[pos])
                for b in range(4):
                    if b == orig_b:
                        continue
                    c = cur.copy()
                    c[pos] = b
                    cands.append(c)
                    moves.append((pos, b))
            if not cands:
                break
            cand_arr = np.stack(cands, axis=0)
            probs = model.predict_proba_numpy(onehot(cand_arr))
            best_i = int(np.argmax(probs))
            best_prob = float(probs[best_i])
            pos_b = moves[best_i]
            if step == 0:
                forbidden_pos.add(pos_b[0])
            cur = cand_arr[best_i]
            cur_prob = best_prob
            step += 1
        cfs.append(cur)
    return cfs


def fimo_scan_hits(meme_path: str, seqs: np.ndarray, p_thresh: float = 1e-4) -> tuple[np.ndarray, np.ndarray]:
    """Run memelite.fimo on (N, 101) int8 sequences.

    Returns:
        has_hit: bool array (N,) whether sequence has >=1 hit with p < p_thresh
        best_p: float array (N,) minimum p-value per sequence (1.0 if no hits returned)
    """
    X_oh = onehot(seqs)
    hits_list = fimo(meme_path, X_oh, threshold=p_thresh)
    n = len(seqs)
    has_hit = np.zeros(n, dtype=bool)
    best_p = np.ones(n, dtype=np.float64)

    # memelite.fimo returns a list of DataFrames (one per motif) or a single DataFrame
    if isinstance(hits_list, list):
        df_hits = pd.concat(hits_list, ignore_index=True) if len(hits_list) > 0 else pd.DataFrame()
    else:
        df_hits = hits_list

    if df_hits is not None and len(df_hits) > 0:
        # sequence_name is 0..n-1 (int or str) when passing numpy array
        for _, row in df_hits.iterrows():
            s_idx = int(row["sequence_name"])
            pval = float(row["p-value"])
            if pval < p_thresh:
                has_hit[s_idx] = True
            if pval < best_p[s_idx]:
                best_p[s_idx] = pval
    return has_hit, best_p


def score_counterfactuals(
    orig_seqs: np.ndarray,
    cf_seqs_per_query: list[list[np.ndarray]],
    model1: RegCNN,
    model2: RegCNN,
    meme_path: str,
    mutable_len: int = 41,
) -> dict:
    """Compute Section 7.2 metrics (median & IQR) across queries."""
    n_q = len(orig_seqs)
    L = orig_seqs.shape[1]

    # Pre-scan originals with FIMO (use threshold=1.0 or 1e-4; use 1e-4 for hit presence, 1.0 for best_p?)
    # Using threshold=1e-2 to capture best-hit p-value drop cleanly while checking <1e-4 for hit presence
    orig_has_hit, orig_best_p = fimo_scan_hits(meme_path, orig_seqs, p_thresh=1e-4)

    valid_rates = []
    sparsity_all = []
    delta_gc_all = []
    diversity_per_q = []
    motif_created_flags = []
    pval_drops = []
    transfer_flags = []

    for q_i in range(n_q):
        orig = orig_seqs[q_i]
        orig_gc = float(gc_content(orig[None, :])[0])
        cands = cf_seqs_per_query[q_i]

        # Predict with model1 & model2
        cand_arr = np.stack(cands, axis=0)
        p1 = model1.predict_proba_numpy(onehot(cand_arr))
        p2 = model2.predict_proba_numpy(onehot(cand_arr))
        cf_has_hit, cf_best_p = fimo_scan_hits(meme_path, cand_arr, p_thresh=1e-4)

        # Unique & valid (P1 >= 0.5)
        seen = set()
        valid_indices = []
        for j in range(len(cands)):
            s_str = "".join(ALPHABET[b] for b in cands[j])
            if p1[j] >= 0.5 and s_str not in seen:
                seen.add(s_str)
                valid_indices.append(j)
            elif p1[j] >= 0.5:
                # Duplicate valid CF still has metrics, but % Valid CFs requires unique & target class
                pass

        valid_rates.append(len(valid_indices) / len(cands))

        # Compute per-valid-CF metrics
        for j in valid_indices:
            d_h = int(np.sum(cands[j] != orig))
            sparsity_all.append(d_h)
            cf_gc = float(gc_content(cands[j][None, :])[0])
            delta_gc_all.append(cf_gc - orig_gc)
            # Motif creation: FIMO hit in CF that was absent in original
            created = bool(cf_has_hit[j] and not orig_has_hit[q_i])
            motif_created_flags.append(1.0 if created else 0.0)
            # Best-hit p-value drop (-log10(cf_p) - -log10(orig_p))
            pval_drops.append(float(-np.log10(max(cf_best_p[j], 1e-12)) - (-np.log10(max(orig_best_p[q_i], 1e-12)))))
            transfer_flags.append(1.0 if p2[j] >= 0.5 else 0.0)

        # Diversity: mean pairwise Hamming distance among the k CFs
        if len(cands) >= 2:
            dists = []
            for a in range(len(cands)):
                for b in range(a + 1, len(cands)):
                    dists.append(int(np.sum(cands[a] != cands[b])))
            diversity_per_q.append(float(np.mean(dists)))

    def _stats(arr):
        if len(arr) == 0:
            return {"median": float("nan"), "q25": float("nan"), "q75": float("nan"), "mean": float("nan")}
        a = np.asarray(arr, dtype=np.float64)
        return {
            "median": float(np.median(a)),
            "q25": float(np.percentile(a, 25)),
            "q75": float(np.percentile(a, 75)),
            "mean": float(np.mean(a)),
        }

    med_edits = _stats(sparsity_all)["median"]
    return {
        "n_queries": n_q,
        "valid_cf_rate": float(np.mean(valid_rates)),
        "sparsity_edits": _stats(sparsity_all),
        "frac_window_rewritten": float(med_edits / mutable_len) if not np.isnan(med_edits) else float("nan"),
        "proximity": float(1.0 - med_edits / L) if not np.isnan(med_edits) else float("nan"),
        "delta_gc": _stats(delta_gc_all),
        "diversity_pairwise_hamming": _stats(diversity_per_q),
        "motif_creation_rate": float(np.mean(motif_created_flags)) if motif_created_flags else 0.0,
        "neg_log10_pval_drop": _stats(pval_drops),
        "transferability": float(np.mean(transfer_flags)) if transfer_flags else 0.0,
    }


def format_alignment(orig: np.ndarray, cf: np.ndarray, meme_path: str, model1: RegCNN, model2: RegCNN, query_id: int, start: int = 28, end: int = 75) -> str:
    """Format a text alignment (positions 28..75) showing edits and FIMO hits."""
    p1_o = float(model1.predict_proba_numpy(onehot(orig[None, :]))[0])
    p1_c = float(model1.predict_proba_numpy(onehot(cf[None, :]))[0])
    p2_c = float(model2.predict_proba_numpy(onehot(cf[None, :]))[0])
    edits = int(np.sum(orig != cf))

    s_orig = "".join(ALPHABET[b] for b in orig[start:end])
    s_cf = "".join(ALPHABET[b] for b in cf[start:end])
    s_mark = "".join("^" if orig[p] != cf[p] else " " for p in range(start, end))

    # FIMO hits on CF
    hits = fimo(meme_path, onehot(cf[None, :]), threshold=1e-4)
    df_h = pd.concat(hits, ignore_index=True) if isinstance(hits, list) and len(hits) > 0 else hits
    hit_track = [" "] * (end - start)
    hit_desc = []
    if df_h is not None and len(df_h) > 0:
        for _, r in df_h.iterrows():
            hs, he = int(r["start"]), int(r["end"])
            pv = float(r["p-value"])
            hit_desc.append(f"at {hs}-{he} (p={pv:.2e})")
            for p in range(max(start, hs), min(end, he)):
                hit_track[p - start] = "-"
            if start <= hs < end:
                hit_track[hs - start] = "["
            if start < he <= end:
                hit_track[he - start - 1] = "]"

    lines = [
        f"query #{query_id}  edits={edits}  P(bound): {p1_o:.3f} -> {p1_c:.3f}  second model: {p2_c:.3f}",
        f"original  {s_orig}",
        f"counterf  {s_cf}",
        f"edits     {s_mark}",
        f"FIMO hit  {''.join(hit_track)}  {' ; '.join(hit_desc) if hit_desc else '(none)'}",
    ]
    return "\n".join(lines)


def run_tier(tier: int, n_queries: int = 30, k: int = 4, mutable_start: int = 40, mutable_end: int = 61, max_iter: int = 1500):
    os.makedirs("results", exist_ok=True)
    torch.set_num_threads(1)
    set_seed(42)

    if tier == 0:
        d0 = simulate_tier0(n_total=10000, L=101, seed=42)
        X_tr, y_tr, _ = d0["train"]
        X_te, y_te, _ = d0["test"]
        m1_path, m2_path = "results/tier0_seed0.pt", "results/tier0_seed1.pt"
        meme_path = "tier0_GATA1.meme"
    else:
        tr1, _, te1 = load_tier1("tier1_CTCF_K562.npz")
        X_tr, y_tr = tr1
        X_te, y_te = te1
        m1_path, m2_path = "results/tier1_seed0.pt", "results/tier1_seed1.pt"
        meme_path = "tier1_CTCF_K562.meme"

    model1 = RegCNN()
    model1.load_state_dict(torch.load(m1_path, weights_only=True))
    model1.eval()

    model2 = RegCNN()
    model2.load_state_dict(torch.load(m2_path, weights_only=True))
    model2.eval()

    # Select n_queries test sequences scored negative by model1 (P < 0.5)
    te_probs = model1.predict_proba_numpy(onehot(X_te))
    neg_idx = np.where((y_te == 0) & (te_probs < 0.5))[0][:n_queries]
    query_seqs = X_te[neg_idx]

    # Build DiCE Data object using 1000 training sequences (ensures all 4 levels per col)
    ref_seqs = X_tr[:1000]
    ref_labels = (model1.predict_proba_numpy(onehot(ref_seqs)) >= 0.5).astype(int)
    df_ref = pd.DataFrame([list(s) for s in seqs_to_strings(ref_seqs)], columns=COLS)
    df_ref["bound"] = ref_labels

    d = dice_ml.Data(dataframe=df_ref, continuous_features=[], outcome_name="bound")
    t = DataTransfomer("ohe-min-max")
    t.feed_data_params(d)
    t.initialize_transform_func()
    enc = [c for c in t.transform(df_ref.iloc[[0]]).columns if c != "bound"]

    mutable_idx = list(range(mutable_start, mutable_end))
    mutable_cols = [f"p{i:03d}" for i in mutable_idx]

    query_df_all = pd.DataFrame([list(s) for s in seqs_to_strings(query_seqs)], columns=COLS)

    # 1. Greedy baseline
    t0 = time.perf_counter()
    cfs_greedy = [greedy_counterfactuals(model1, query_seqs[i], mutable_idx, k=k) for i in range(n_queries)]
    t_greedy = (time.perf_counter() - t0) / n_queries
    print(f"[Tier {tier} Greedy] done in {t_greedy:.3f}s/query")

    # 2. DiCE genetic
    m_gen = dice_ml.Model(model=SklearnWrapper(model1), backend="sklearn")
    exp_gen = dice_ml.Dice(d, m_gen, method="genetic")
    cfs_genetic = []
    t0 = time.perf_counter()
    for i in range(n_queries):
        res = exp_gen.generate_counterfactuals(
            query_df_all.iloc[[i]], total_CFs=k, desired_class=1,
            features_to_vary=mutable_cols, proximity_weight=0.0,
        )
        cf_df = res.cf_examples_list[0].final_cfs_df[COLS]
        cands_g = list(strings_to_seqs(["".join(row) for row in cf_df.values]))
        while len(cands_g) < k:
            cands_g.append(query_seqs[i].copy())
        cfs_genetic.append(cands_g[:k])
    t_genetic = (time.perf_counter() - t0) / n_queries
    print(f"[Tier {tier} DiCE genetic] done in {t_genetic:.2f}s/query")

    # 3. DiCE gradient
    m_grad = dice_ml.Model(model=FlatWrapper(model1, enc), backend="PYT", func="ohe-min-max")
    exp_grad = dice_ml.Dice(d, m_grad, method="gradient")
    cfs_gradient = []
    t0 = time.perf_counter()
    for i in range(n_queries):
        try:
            res = exp_grad.generate_counterfactuals(
                query_df_all.iloc[[i]], total_CFs=k, desired_class=1,
                features_to_vary=mutable_cols, min_iter=60, max_iter=150, learning_rate=0.15,
            )
            cf_df = res.cf_examples_list[0].final_cfs_df[COLS]
            cands = list(strings_to_seqs(["".join(row) for row in cf_df.values]))
        except Exception as e:
            print(f"[Tier {tier} DiCE gradient] query {i} failed: {e}")
            cands = []
        while len(cands) < k:
            cands.append(query_seqs[i].copy())
        cfs_gradient.append(cands[:k])
        if (i + 1) % 5 == 0:
            print(f"  [Tier {tier} DiCE gradient] {i + 1}/{n_queries} queries done ({(time.perf_counter() - t0)/(i+1):.1f}s/q)")
    t_grad = (time.perf_counter() - t0) / n_queries
    print(f"[Tier {tier} DiCE gradient] done in {t_grad:.2f}s/query")

    # Score all three
    metrics = {
        "tier": tier,
        "n_queries": n_queries,
        "k": k,
        "mutable_window": [mutable_start, mutable_end],
        "dice_gradient": {**score_counterfactuals(query_seqs, cfs_gradient, model1, model2, meme_path, len(mutable_idx)), "seconds_per_query": t_grad},
        "dice_genetic": {**score_counterfactuals(query_seqs, cfs_genetic, model1, model2, meme_path, len(mutable_idx)), "seconds_per_query": t_genetic},
        "greedy": {**score_counterfactuals(query_seqs, cfs_greedy, model1, model2, meme_path, len(mutable_idx)), "seconds_per_query": t_greedy},
    }

    with open(f"results/e3_tier{tier}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Save raw counterfactual arrays for E4 and alignment figures
    np.savez(
        f"results/e3_tier{tier}_cfs.npz",
        neg_idx=neg_idx,
        query_seqs=query_seqs,
        cfs_gradient=np.array([[c for c in q] for q in cfs_gradient], dtype=np.int8),
        cfs_genetic=np.array([[c for c in q] for q in cfs_genetic], dtype=np.int8),
        cfs_greedy=np.array([[c for c in q] for q in cfs_greedy], dtype=np.int8),
    )

    # Save text alignments for first 3 queries
    with open(f"results/e3_tier{tier}_alignments.txt", "w", encoding="utf-8") as f:
        for q_i in range(min(3, n_queries)):
            f.write(f"=== Query #{q_i} ===\n")
            f.write("--- DiCE Gradient ---\n")
            f.write(format_alignment(query_seqs[q_i], cfs_gradient[q_i][0], meme_path, model1, model2, q_i) + "\n\n")
            f.write("--- DiCE Genetic ---\n")
            f.write(format_alignment(query_seqs[q_i], cfs_genetic[q_i][0], meme_path, model1, model2, q_i) + "\n\n")
            f.write("--- Greedy ---\n")
            f.write(format_alignment(query_seqs[q_i], cfs_greedy[q_i][0], meme_path, model1, model2, q_i) + "\n\n")

    print(f"Saved Tier {tier} E3 results to results/e3_tier{tier}_metrics.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", type=int, default=0, choices=[0, 1])
    parser.add_argument("--n-queries", type=int, default=30)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--mutable-start", type=int, default=40)
    parser.add_argument("--mutable-end", type=int, default=61)
    parser.add_argument("--max-iter", type=int, default=1500)
    args = parser.parse_args()
    run_tier(
        tier=args.tier,
        n_queries=args.n_queries,
        k=args.k,
        mutable_start=args.mutable_start,
        mutable_end=args.mutable_end,
        max_iter=args.max_iter,
    )
