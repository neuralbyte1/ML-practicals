DSV_3_PR — Code Only
Code cells/source only • notebook outputs and rendered results excluded
import pandas as pd
df = pd.read_csv("sales_data_sample2.csv", encoding="latin1")
category = "PRODUCTLINE"
numeric = "SALES"
summary = df.groupby(category)[numeric].agg(
Mean="mean",
Median="median",
Minimum="min",
Maximum="max",
Standard_Deviation="std"
)
print("Summary Statistics:")
print(summary)
print()
sales_list = df.groupby("PRODUCTLINE")["SALES"].apply(list)
print(sales_list)
print()
categories = ["Classic Cars", "Motorcycles", "Planes"]
filtered_data = df[df["PRODUCTLINE"].isin(categories)]
for category in categories:
data = df[df["PRODUCTLINE"] == category]["SALES"]
print("\nProduct Category:", category)
print("Mean:", data.mean())
print("Median:", data.median())
print("Minimum:", data.min())
print("Maximum:", data.max())
print("Standard Deviation:", data.std())
print("Variance",data.var())
print("25th Percentile:", data.quantile(0.25))
print("50th Percentile:", data.quantile(0.50))
print("75th Percentile:", data.quantile(0.75))
print("90th Percentile:", data.quantile(0.90))
print()
statistics = filtered_data.groupby("PRODUCTLINE")["SALES"].describe()
print("Basic Statistical Details:")
print(statistics)