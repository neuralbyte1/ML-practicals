from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(exist_ok=True)


def find_csv(file_name):
    for folder in (BASE_DIR, BASE_DIR / "data", Path.cwd()):
        if folder.is_dir():
            for candidate in folder.glob("*.csv"):
                if candidate.name.lower() == file_name.lower():
                    return candidate
    return None


def show_and_save(file_name):
    plt.tight_layout()
    plt.savefig(OUT_DIR / file_name, dpi=120)
    plt.show()


def load_data():
    path = find_csv("Mall_Customers.csv")
    if path is not None:
        return pd.read_csv(path)
    print("Mall_Customers.csv not found, using synthetic stand-in data\n")
    rng = np.random.default_rng(42)
    centers = [(26, 20), (26, 78), (55, 50), (88, 17), (88, 82)]
    sizes = [23, 22, 80, 35, 40]
    points = np.vstack(
        [rng.normal(center, 8, (count, 2)) for center, count in zip(centers, sizes)]
    )
    points = np.clip(points, 5, 137).round().astype(int)
    order = rng.permutation(len(points))
    points = points[order]
    return pd.DataFrame(
        {
            "CustomerID": np.arange(1, len(points) + 1),
            "Genre": rng.choice(["Male", "Female"], len(points)),
            "Age": rng.integers(18, 70, len(points)),
            "Annual Income (k$)": points[:, 0],
            "Spending Score (1-100)": np.clip(points[:, 1], 1, 100),
        }
    )


df = load_data()
print(df.head())

X = df[["Annual Income (k$)", "Spending Score (1-100)"]]

kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X)

print("\nCustomer Cluster Labels:")
print(df[["Annual Income (k$)", "Spending Score (1-100)", "Cluster"]].head())

print("\nNumber of Customers in Each Cluster:")
print(df["Cluster"].value_counts().sort_index())

plt.figure(figsize=(8, 6))
for cluster in sorted(df["Cluster"].unique()):
    members = df[df["Cluster"] == cluster]
    plt.scatter(
        members["Annual Income (k$)"],
        members["Spending Score (1-100)"],
        label=f"Cluster {cluster}",
        s=60,
    )

centers = kmeans.cluster_centers_
plt.scatter(centers[:, 0], centers[:, 1], marker="*", s=300, color="black", label="Cluster Centers")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.title("K-Means Clustering of Mall Customers")
plt.legend()
plt.grid(True)
show_and_save("ML-14_kmeans_clusters.png")
