"""
Comparison selection methods for benchmarking against XSSR.
Each function: embeddings in → list of indices out.
"""

import numpy as np
from scipy.spatial.distance import cdist


def select_coreset(target_embs, source_embs, k):
    """
    CoreSet: Greedy k-center / farthest-point sampling.
    
    From: Sener & Savarese 2018 — "Active Learning for CNNs: A Core-Set Approach"
    https://github.com/ozansener/active_learning_coreset
    
    Algorithm: iteratively pick the target sample that is farthest
    from all already-selected samples. Pure geometric diversity.
    No density, no source awareness.
    """
    n = len(target_embs)
    selected = []

    # Initialize: pick point farthest from source centroid
    src_center = source_embs.mean(axis=0, keepdims=True)
    init_dist = cdist(target_embs, src_center, metric="euclidean").squeeze()
    selected.append(int(np.argmax(init_dist)))

    # Greedy farthest-point
    for _ in range(k - 1):
        D = cdist(target_embs, target_embs[selected], metric="euclidean")
        min_dist = D.min(axis=1)
        min_dist[np.array(selected)] = -np.inf
        selected.append(int(np.argmax(min_dist)))

    return selected


def select_random(target_embs, source_embs, k, seed=42):
    """Random baseline selection."""
    rng = np.random.default_rng(seed)
    return rng.choice(len(target_embs), size=k, replace=False).tolist()