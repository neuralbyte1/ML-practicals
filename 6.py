DSV_6_PR — Code Only
Code cells/source only • notebook outputs and rendered results excluded
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
df = pd.read_csv("automobile_clean.csv")
numeric_df = df.select_dtypes(include=['number'])
feature_info = []
for col in df.columns:
if pd.api.types.is_numeric_dtype(df[col]):
inferred_type = "Numeric"
elif pd.api.types.is_object_dtype(df[col]) or isinstance(df[col].dtype, pd.CategoricalDtype):
inferred_type = "Categorical (Nominal/Ordinal)"
feature_info.append({
"Feature": col,
"Inferred Type": inferred_type,
"Pandas dtype": str(df[col].dtype)
})
feature_table = pd.DataFrame(feature_info)
display(feature_table)
num_cols = ["horsepower", "engine-size", "curb-weight", "price"]
fig, axes = plt.subplots(nrows=len(num_cols), ncols=2, figsize=(14, 16))

for i, col in enumerate(num_cols):
sns.histplot(df[col].dropna(), ax=axes[i, 0], kde=True, color="steelblue")
axes[i, 0].set_title("Histogram - " + col)
sns.boxplot(x=df[col], ax=axes[i, 1], color="mediumseagreen")
axes[i, 1].set_title("Boxplot - " + col)
plt.tight_layout()
plt.show()
for col in num_cols:
q1 = df[col].quantile(0.25)
q3 = df[col].quantile(0.75)
iqr = q3 - q1
outliers = df[
(df[col] < q1 - 1.5 * iqr) |
(df[col] > q3 + 1.5 * iqr)
]
print(col, "outliers:", len(outliers))