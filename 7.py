DSV_7_PR — Code Only
Code cells/source only • notebook outputs and rendered results excluded
import pandas as pd
import kagglehub
from kagglehub import KaggleDatasetAdapter
file_path = "Dataset_Facebook.csv"
df = kagglehub.dataset_load(
KaggleDatasetAdapter.PANDAS,
"mrsohelranapro/facebook-metrics-dataset",
file_path,
pandas_kwargs={"sep": ";"}
)
print("First 5 records:", df.head())
df.head()
df.shape
df.columns
subset1 = df[["Type", "Category", "Page total likes"]]
print(subset1.head())
subset2 = df[df["Type"] == "Photo"]
print(subset2.head())
subset3 = df.loc[df["Type"] == "Photo",
["Type", "Category", "Page total likes"]]
print(subset3.head())
df1 = df[["Type", "Category", "Page total likes"]]
df2 = df[["Type", "Lifetime Post Total Reach"]]
merged_data = pd.merge(df1, df2, on="Type")
print(merged_data.head())
sorted_data = merged_data.sort_values("Lifetime Post Total Reach")
print(sorted_data.head())
sorted_data = merged_data.sort_values(by=["Page total likes", "Lifetime Post Total Reach"], ascending=False)
print(sorted_data.head())
transposed_data = df.head().T
transposed_data

data = df[["Type", "Category", "like", "share", "comment"]]
print("Original Data")
print(data.head())
melted = df.melt(
id_vars=["Type", "Category"],
value_vars=["like", "share", "comment"],
var_name="Interaction",
value_name="Count"
)
print()
print("Reshaping: Wide ® Long")
print(melted.head())
print()
pivoted = melted.pivot_table(
index=["Type", "Category"],
columns="Interaction",
values="Count",
aggfunc="mean"
)
print("Reshaping: Long ® Wide")
print(pivoted.head())