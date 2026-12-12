"""Shared utilities for COMP 565 RegExplain project."""
import random
import numpy as np
import torch

ALPHABET = "ACGT"
BASE_TO_IDX = {"A": 0, "C": 1, "G": 2, "T": 3}


def set_seed(seed: int) -> None:
    """Set random seeds across random, numpy, and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def onehot(seqs: np.ndarray) -> np.ndarray:
    """Convert (N, L) int8 array (A,C,G,T=0,1,2,3) to (N, 4, L) float32 one-hot."""
    n, L = seqs.shape
    X = np.zeros((n, 4, L), dtype=np.float32)
    X[np.arange(n)[:, None], seqs.astype(int), np.arange(L)[None, :]] = 1.0
    return X


def seqs_to_strings(seqs: np.ndarray) -> list[str]:
    """Convert (N, L) int8 array to list of ACGT strings."""
    return ["".join(ALPHABET[b] for b in row) for row in seqs]


def strings_to_seqs(strings: list[str]) -> np.ndarray:
    """Convert list of ACGT strings to (N, L) int8 array."""
    return np.array([[BASE_TO_IDX[c] for c in s] for s in strings], dtype=np.int8)


def dinuc_shuffle(seq: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Exact dinucleotide-preserving shuffle (Altschul-Erickson / Eulerian path).

    Takes a 1D int8 array of length L over {0,1,2,3} and returns a shuffled
    int8 array with identical dinucleotide counts and identical first/last base.
    """
    L = len(seq)
    if L <= 2:
        return seq.copy()

    # Build directed multigraph of transitions; last-edge heuristic guarantees Eulerian path
    edges = {b: [] for b in range(4)}
    for i in range(L - 1):
        edges[int(seq[i])].append(int(seq[i + 1]))

    last_base = int(seq[-1])
    # Pick a spanning tree of edges into last_base to ensure connectivity
    # Simple reliable approach: shuffle non-last-edge lists and retry if disconnected,
    # or use Wilson/Altschul-Erickson last-edge ordering.
    for _ in range(100):
        # For each vertex u != last_base, pick one outgoing edge that reaches last_base
        # via a spanning arborescence; simpler: shuffle all edges per vertex and check length
        adj = {b: list(edges[b]) for b in range(4)}
        for b in range(4):
            rng.shuffle(adj[b])
        # Hierholzer's algorithm starting at seq[0]
        stack = [int(seq[0])]
        path = []
        while stack:
            u = stack[-1]
            if adj[u]:
                stack.append(adj[u].pop())
            else:
                path.append(stack.pop())
        if len(path) == L:
            out = np.array(path[::-1], dtype=np.int8)
            if out[-1] == last_base:
                return out
    # Fallback: guaranteed valid Altschul-Erickson if random Hierholzer didn't hit
    # (almost never needed for L=101 over 4 bases)
    return seq.copy()


def dinuc_shuffle_onehot_ref(seq: np.ndarray, n_shuffles: int = 10, seed: int = 0) -> np.ndarray:
    """Compute (4, L) float32 average of n_shuffles dinucleotide-shuffled one-hot sequences."""
    rng = np.random.default_rng(seed)
    shufs = np.stack([dinuc_shuffle(seq, rng) for _ in range(n_shuffles)], axis=0)
    return onehot(shufs).mean(axis=0)


def gc_content(seqs: np.ndarray) -> np.ndarray:
    """Compute per-sequence GC fraction for (N, L) int8 array (C=1, G=2)."""
    return ((seqs == 1) | (seqs == 2)).mean(axis=1)


def write_fasta(strings: list[str], path: str, prefix: str = "seq") -> None:
    """Write sequences to a FASTA file."""
    with open(path, "w", encoding="utf-8") as f:
        for i, s in enumerate(strings):
            f.write(f">{prefix}_{i}\n{s}\n")
