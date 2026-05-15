import argparse

import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.cluster import KMeans
from sklearn.cluster import AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score


def _load_credit_card(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    # Typical Kaggle "CC GENERAL" schema includes a CUST_ID column.
    if "CUST_ID" in df.columns:
        df = df.drop(columns=["CUST_ID"])
    # Basic cleanup: numeric-only, fill missing with median.
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.fillna(df.median(numeric_only=True))
    return df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate clustering quality (no 'accuracy' for unsupervised). Tries multiple algorithms."
    )
    parser.add_argument("--csv", default="data/Credit_Card_Dataset.csv")
    parser.add_argument("--k_min", type=int, default=2)
    parser.add_argument("--k_max", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    csv_path = str((base_dir / args.csv).resolve()) if not Path(args.csv).is_absolute() else args.csv

    df = _load_credit_card(csv_path)
    X = df.values

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    rows: list[dict] = []
    best = None

    for k in range(args.k_min, args.k_max + 1):
        # KMeans
        km = KMeans(n_clusters=k, init="k-means++", n_init=20, random_state=args.seed)
        km_labels = km.fit_predict(Xs)
        rows.append(
            {
                "algo": "kmeans",
                "k": k,
                "inertia": float(km.inertia_),
                "silhouette": float(silhouette_score(Xs, km_labels)),
                "davies_bouldin": float(davies_bouldin_score(Xs, km_labels)),
                "calinski_harabasz": float(calinski_harabasz_score(Xs, km_labels)),
                "bic": np.nan,
            }
        )

        # Agglomerative (Ward)
        agg = AgglomerativeClustering(n_clusters=k, linkage="ward")
        agg_labels = agg.fit_predict(Xs)
        rows.append(
            {
                "algo": "agglomerative_ward",
                "k": k,
                "inertia": np.nan,
                "silhouette": float(silhouette_score(Xs, agg_labels)),
                "davies_bouldin": float(davies_bouldin_score(Xs, agg_labels)),
                "calinski_harabasz": float(calinski_harabasz_score(Xs, agg_labels)),
                "bic": np.nan,
            }
        )

        # Gaussian Mixture (full covariance) with BIC
        gmm = GaussianMixture(n_components=k, covariance_type="full", random_state=args.seed)
        gmm_labels = gmm.fit_predict(Xs)
        rows.append(
            {
                "algo": "gmm_full",
                "k": k,
                "inertia": np.nan,
                "silhouette": float(silhouette_score(Xs, gmm_labels)),
                "davies_bouldin": float(davies_bouldin_score(Xs, gmm_labels)),
                "calinski_harabasz": float(calinski_harabasz_score(Xs, gmm_labels)),
                "bic": float(gmm.bic(Xs)),
            }
        )

        # Track best by silhouette (higher is better)
        for r in rows[-3:]:
            if best is None or r["silhouette"] > best["silhouette"]:
                best = r

    report = pd.DataFrame(rows).sort_values(["algo", "k"]).reset_index(drop=True)
    print("=" * 72)
    print("CUSTOMER SEGMENTATION — CLUSTER QUALITY REPORT (multiple algorithms)")
    print("=" * 72)
    print(report.to_string(index=False))
    print(f"\nBest by silhouette: algo={best['algo']} k={int(best['k'])}")
    print(
        "Best metrics:",
        f"silhouette={best['silhouette']:.4f},",
        f"davies_bouldin={best['davies_bouldin']:.4f},",
        f"calinski_harabasz={best['calinski_harabasz']:.1f}",
    )


if __name__ == "__main__":
    main()

