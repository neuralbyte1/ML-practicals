Experiment 14:- K-Means clustering
Dataset:- Mall Customers Dataset
CODE:- 
import pandas as pd 
import matplotlib.pyplot as plt 
from sklearn.cluster import KMeans

df = pd.read_csv("Mall_Customers.csv") 
print(df.head())

X = df[["Annual Income (k$)", "Spending Score (1-100)"]]

kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)

df["Cluster"] = kmeans.fit_predict(X)

print("\nCustomer Cluster Labels:") 
print(df[["Annual Income (k$)", "Spending Score (1-100)", "Cluster"]].head())
print("\nNumber of Customers in Each Cluster:") print(df["Cluster"].value_counts().sort_index())

plt.figure(figsize=(8, 6)) for cluster in sorted(df["Cluster"].unique()): 
data = df[df["Cluster"] == cluster] 
plt.scatter(data["Annual Income (k$)"], data["Spending Score (1-100)"], label=f"Cluster {cluster}", s=60)

centers = kmeans.cluster_centers_ 
plt.scatter(centers[:, 0], centers[:, 1], marker="*", s=300, color="black", label="Cluster Centers") 
plt.xlabel("Annual Income (k$)") 
plt.ylabel("Spending Score (1-100)") 
plt.title("K-Means Clustering of Mall Customers") 
plt.legend() 
plt.grid(True) 
plt.tight_layout() 
plt.show()
