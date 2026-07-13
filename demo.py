"""Minimal runnable demo for MDL-GBG + agglomerative clustering."""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from ucimlrepo import fetch_ucirepo

from mdl_gbg import cluster_with_ac, clustering_accuracy


def main() -> None:
    # X, y = load_iris(return_X_y=True)

    ucirepo = fetch_ucirepo(id=891)
    print(f"Dataset Name: {ucirepo.metadata.name}")
    X = np.array(ucirepo.data.features)
    # X = X[:, 1:-1]
    # ucirepo.data.targets = np.array(ucirepo.data.targets).ravel()
    print(X)
    print(ucirepo.data.features.shape)
    print(len(np.unique(ucirepo.data.targets)))
    print(ucirepo.data.targets.shape)   # for numpy arrays

    y = ucirepo.data.targets.iloc[:, 0]  # Convert labels to numbers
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
