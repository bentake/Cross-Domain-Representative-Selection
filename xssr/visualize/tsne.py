import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE


def plot_tsne(src_npy: str, tgt_npy: str, out_png: str):
    src = np.load(src_npy)
    tgt = np.load(tgt_npy)

    X = np.concatenate([src, tgt], axis=0)
    y = np.array([0] * len(src) + [1] * len(tgt))

    perplexity = max(5, min(30, len(X) // 3))
    tsne = TSNE(n_components=2, init="pca", perplexity=perplexity, learning_rate="auto")
    X2 = tsne.fit_transform(X)

    plt.figure()
    plt.scatter(X2[y == 0, 0], X2[y == 0, 1], s=6, label="source", alpha=0.7)
    plt.scatter(X2[y == 1, 0], X2[y == 1, 1], s=6, label="target", alpha=0.7)
    plt.legend()
    plt.title("t-SNE: Source vs Target Domain")
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    print(f"Saved {out_png}")
