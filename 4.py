DSV_4_PR — Code Only
Code cells/source only • notebook outputs and rendered results excluded
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
df = pd.read_csv("test.csv")
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
hist_configs = [("distance", "skyblue"), ("dep_delay", "orange"), ("arr_delay", "green")]
for ax, (col, color) in zip(axes, hist_configs):
sns.histplot(df[col].dropna(), bins=30, kde=True, color=color, ax=ax)
ax.set_title(f"Distribution of {col}")
plt.tight_layout()
plt.show()
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
sns.scatterplot(data=df, x="distance", y="dep_delay", alpha=0.5, color="blue", ax=axes[0])
sns.scatterplot(data=df, x="distance", y="arr_delay", alpha=0.5, color="red", ax=axes[1])
plt.tight_layout()
plt.show()
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
sns.boxplot(data=df, x="carrier", y="dep_delay", ax=axes[0])
sns.boxplot(data=df, x="carrier", y="arr_delay", ax=axes[1])
sns.boxplot(data=df, x="origin", y="dep_delay", ax=axes[2])
axes[0].set_title("Departure Delay by Carrier")
axes[1].set_title("Arrival Delay by Carrier")
axes[2].set_title("Departure Delay by Origin")
plt.tight_layout()
plt.show()
plt.figure(figsize=(8, 6))
correlation = df[["distance", "dep_delay", "arr_delay", "air_time"]].corr()
sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Matrix")
plt.show()
for col in ["dep_delay", "arr_delay", "distance"]:
print(f"\nAverage {col}:\n{df[col].mean()}")