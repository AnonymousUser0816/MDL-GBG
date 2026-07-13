"""Minimal runnable demo for MDL-GBG + agglomerative clustering."""

import numpy as np
from sklearn.datasets import load_wine
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from mdl_gbg import cluster_with_ac, clustering_accuracy


def main() -> None:
    X, y = load_wine(return_X_y=True)
    
    n_clusters = len(np.unique(y))
    labels = cluster_with_ac(X, K=n_clusters)

    print("MDL-GBG demo on Iris")
    print(f"Samples: {X.shape[0]}")
    print(f"Features: {X.shape[1]}")
    print(f"Clusters: {n_clusters}")
    print(f"ARI: {adjusted_rand_score(y, labels):.4f}")
    print(f"ACC: {clustering_accuracy(y, labels):.4f}")
    print(f"NMI: {normalized_mutual_info_score(y, labels):.4f}")


if __name__ == "__main__":
    main()
