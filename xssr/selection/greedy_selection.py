import json
import numpy as np
from scipy.spatial.distance import cdist


def _coverage_distances(target: np.ndarray, selected_idx: list, metric: str = "euclidean") -> np.ndarray:
    if not selected_idx:
        return np.full(target.shape[0], np.inf, dtype=np.float32)
    D = cdist(target, target[selected_idx], metric=metric)
    return D.min(axis=1)


def _normalize_scores(scores: np.ndarray) -> np.ndarray:
    """Z-score normalize."""
    return (scores - scores.mean()) / (scores.std() + 1e-8)


def density_scores(target_embs: np.ndarray, k: int = 5, metric: str = "euclidean") -> np.ndarray:
    """
    Density score: average distance to k nearest neighbors (INVERTED).
    High score = sample is in a DENSE region (many neighbors nearby).
    These are the most REPRESENTATIVE samples.
    """
    D = cdist(target_embs, target_embs, metric=metric)
    np.fill_diagonal(D, np.inf)
    # Get k nearest neighbor distances
    knn = np.partition(D, k, axis=1)[:, :k]
    mean_knn = knn.mean(axis=1)
    # Invert: small distance = dense region = high score
    return -mean_knn


def diversity_scores(target_embs: np.ndarray, selected_idx: list, metric: str = "euclidean") -> np.ndarray:
    """Distance to nearest already-selected sample. High = far from selected."""
    n = target_embs.shape[0]
    if len(selected_idx) == 0:
        return np.ones(n, dtype=np.float32)
    selected = target_embs[selected_idx]
    d = cdist(target_embs, selected, metric=metric)
    return d.min(axis=1)


def novelty_scores(target_embs: np.ndarray, source_embs: np.ndarray, metric: str = "euclidean") -> np.ndarray:
    """Distance to nearest source sample. High = different from source."""
    D = cdist(target_embs, source_embs, metric=metric)
    return D.min(axis=1)


def combined_score(
    target_embs: np.ndarray,
    source_embs: np.ndarray,
    selected_idx: list,
    alpha: float = 0.0,
    density_weight: float = 0.3,
    metric: str = "euclidean",
    density_k: int = 5,
) -> np.ndarray:
    """
    Score = density_weight * Density + (1 - density_weight) * [alpha * Novelty + (1-alpha) * Diversity]
    
    - Density: prefer representative samples (from dense target regions)
    - Diversity: prefer spread across target domain
    - Novelty: prefer samples different from source
    
    Default: 30% density + 70% diversity = representative + spread out
    """
    dens = _normalize_scores(density_scores(target_embs, k=density_k, metric=metric))
    div = _normalize_scores(diversity_scores(target_embs, selected_idx, metric=metric))
    nov = _normalize_scores(novelty_scores(target_embs, source_embs, metric=metric))
    
    selection_score = alpha * nov + (1 - alpha) * div
    return density_weight * dens + (1 - density_weight) * selection_score


def _greedy_select_core(target, source, k, alpha, density_weight, density_k, metric="euclidean"):
    """Run greedy selection for exactly k samples. Returns indices."""
    # Pre-compute static scores (don't change between iterations)
    dens = _normalize_scores(density_scores(target, k=density_k, metric=metric))
    nov = _normalize_scores(novelty_scores(target, source, metric=metric))
    
    selected = []
    for _ in range(k):
        # Only diversity changes each iteration
        div = _normalize_scores(diversity_scores(target, selected, metric=metric))
        
        selection_score = alpha * nov + (1 - alpha) * div
        s = density_weight * dens + (1 - density_weight) * selection_score
        
        if selected:
            s[np.array(selected, dtype=int)] = -np.inf
        idx = int(np.argmax(s))
        selected.append(idx)
    return selected


def auto_calibrate_alpha(
    target: np.ndarray,
    source: np.ndarray,
    metric: str = "euclidean",
    candidates: list = None,
    probe_k: int = None,
    density_weight: float = 0.3,
    density_k: int = 5,
) -> float:
    """
    Data-driven alpha selection: try multiple alphas, pick the one
    whose selected samples best cover the target distribution.
    """
    if candidates is None:
        candidates = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
    
    if probe_k is None:
        probe_k = max(10, min(30, len(target) // 10))
    
    print(f"[auto_alpha] Testing {len(candidates)} candidates with probe_k={probe_k}")
    
    best_alpha = 0.0
    best_coverage = np.inf
    
    for alpha in candidates:
        selected = _greedy_select_core(target, source, probe_k, alpha,
                                       density_weight, density_k, metric)
        cov = _coverage_distances(target, selected, metric=metric)
        mean_cov = float(cov.mean())
        print(f"[auto_alpha]   alpha={alpha:.2f} -> mean_coverage={mean_cov:.6f}")
        
        if mean_cov < best_coverage:
            best_coverage = mean_cov
            best_alpha = alpha
    
    print(f"[auto_alpha] Selected alpha={best_alpha:.2f} (best coverage={best_coverage:.6f})")
    return best_alpha


def greedy_select(
    target_embs_path: str,
    source_embs_path: str,
    k: int = None,
    alpha: float = 0.5,
    out_path: str = "selected.json",
    metric: str = "euclidean",
    max_k: int = 100,
    min_k: int = 10,
    auto_alpha: bool = False,
    alpha_candidates: list = None,
    probe_k: int = None,
    density_weight: float = 0.3,
    density_k: int = 5,
    budget_pct: float = None,
    auto_k: bool = False,
):
    target = np.load(target_embs_path)
    source = np.load(source_embs_path)
    n_target = len(target)

    print(f"[selection] Target: {n_target} samples, Source: {len(source)} samples")
    print(f"[selection] Density weight: {density_weight}, Density k: {density_k}")

    # Auto-alpha
    if auto_alpha:
        alpha = auto_calibrate_alpha(
            target=target, source=source, metric=metric,
            candidates=alpha_candidates, probe_k=probe_k,
            density_weight=density_weight, density_k=density_k,
        )

    # Determine k (number of samples to select)
    if budget_pct is not None:
        k = max(min_k, int(n_target * budget_pct / 100))
        print(f"[selection] Budget: {budget_pct}% -> k={k}")
    elif k is not None:
        print(f"[selection] Fixed k={k}")
    elif auto_k:
        # Use percentage-based budget: 20% of target, clamped to [min_k, max_k]
        k = max(min_k, min(max_k, int(n_target * 0.20)))
        print(f"[selection] Auto-k: 20% of {n_target} -> k={k}")
    else:
        raise ValueError("Provide k, budget_pct, or enable auto_k")

    k = min(k, max_k, n_target)

    # Run selection
    selected = _greedy_select_core(target, source, k, alpha,
                                    density_weight, density_k, metric)

    # Report coverage
    cov = _coverage_distances(target, selected, metric=metric)
    print(f"[selection] Mean coverage distance: {cov.mean():.6f}")

    with open(out_path, "w") as f:
        json.dump({
            "selected_indices": selected,
            "alpha": round(alpha, 6),
            "density_weight": density_weight,
            "n_selected": len(selected),
        }, f, indent=2)
    print(f"Selected {len(selected)} samples (alpha={alpha:.4f}, density_weight={density_weight})")
    print(f"Saved selection to {out_path}")