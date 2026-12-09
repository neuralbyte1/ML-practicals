DSV_2_PR — Code Only
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
df = pd.DataFrame({
'Customer Id': [201, 202, 203, 204, 205,206, 207, 208, 209, 210],
'Product': ['Laptop', 'T.V', 'Laptop', 'Smartphone', 'Camera', 'Smartphone', 'Smartphone', 'T.V',
'Laptop', 'Camera'],
'Rating':[7,np.nan,8,2,5,6,7,5,9,np.nan],
'Review Length': [185, 155, np.nan, 174,189, 181, 160, 167, 188, 116],
'Sentiment': ['Positive', 'Neutral','Positive', 'Negative', 'Negative', 'Positive', 'Negative', 'Neutral',
'Positive', 'Negative'],
'Response Time':[4,2,7,1,6,9,100,2,4,np.nan]
})
print(df)
print(df.describe())
df.isnull().sum()
df['Rating']=df['Rating'].fillna(df['Rating'].median())
df['Review Length']=df['Review Length'].fillna(df['Review Length'].mean())
df['Response Time']=df['Response Time'].fillna(df['Response Time'].mean())
df.isnull().sum()
print(df.describe())
def range(col):
q1=np.quantile(col,0.25)
q2=np.quantile(col,0.50)
q3=np.quantile(col,0.75)
iqr=q3-q1
lower_limit=q1-(1.5*iqr)
upper_limit=q3+(1.5*iqr)
return [lower_limit,upper_limit]
arr=[2,4,5,6,7,8,9,10,12]
print(range(arr))
print(df)
for i in df:
if(df[i].dtype=='int64' or df[i].dtype=='float64'):
lower , upper=range(df[i])
print(i, lower, upper)
for j,val in enumerate(df[i]):
if val<lower:
df.loc[j,i]=lower
elif val>upper:
df.loc[j,i]=upper
print(df)
sns.boxplot(data=df)
plt.show()
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
sns.histplot(df["Rating"], bins=10, kde=True, ax=axes[0])
axes[0].set_title("Rating Distribution")
axes[0].set_xlabel("Rating")
axes[0].set_ylabel("Count")
sns.histplot(df["Review Length"], bins=10, kde=True, ax=axes[1])
axes[1].set_title("Review Length Distribution")
axes[1].set_xlabel("Review Length")
axes[1].set_ylabel("Count")
sns.histplot(df["Response Time"], bins=10, kde=True, ax=axes[2])
axes[2].set_title("Response Time Distribution")
axes[2].set_xlabel("Response Time")
axes[2].set_ylabel("Count")
plt.tight_layout()
plt.show()
fig,axes=plt.subplots(1,3,figsize=(15,5))
sns.histplot(df["Rating"], bins=20,kde=True,ax=axes[0])
df["log_rating"]=np.log1p(df["Rating"])
sns.histplot(df["log_rating"], bins=20,kde=True,ax=axes[1])
df["squared_rating"]=df["Rating"]**2
sns.histplot(df["squared_rating"], bins=20,kde=True,ax=axes[2])
plt.tight_layout()
plt.show()
fig,axes=plt.subplots(1,3,figsize=(15,5))
sns.histplot(df["Review Length"], bins=20,kde=True,ax=axes[0])
df["log_review_len"]=np.log1p(df["Review Length"])
sns.histplot(df["log_review_len"], bins=20,kde=True,ax=axes[1])
df["squared_review_len"]=df["Review Length"]**2
sns.histplot(df["squared_review_len"], bins=20,kde=True,ax=axes[2])
plt.tight_layout()
plt.show()
fig,axes=plt.subplots(1,3,figsize=(15,5))
sns.histplot(df["Response Time"], bins=20,kde=True,ax=axes[0])
df["log_response_time"]=np.log1p(df["Response Time"])
sns.histplot(df["log_response_time"], bins=20,kde=True,ax=axes[1])
df["squared_Response_time"]=df["Response Time"]**2
sns.histplot(df["squared_Response_time"], bins=20,kde=True,ax=axes[2])
plt.tight_layout()
plt.show()
fig,axes=plt.subplots(1,3,figsize=(15,5))
sns.histplot(df["Rating"], bins=20,kde=True,ax=axes[0])
df["log_rating"]=np.log1p(df["Rating"])
sns.histplot(df["log_rating"], bins=20,kde=True,ax=axes[1])
df["squared_rating"]=df["Rating"]**2
sns.histplot(df["squared_rating"], bins=20,kde=True,ax=axes[2])
plt.tight_layout()
plt.show()
from sklearn.preprocessing import MinMaxScaler
scaler=MinMaxScaler()
df[["normalized_Rating","normalized_log_rating","normalized_squared_rating"]]=scaler.fit_transform(df[[
"Rating","log_rating","squared_rating"]])
fig,axes=plt.subplots(1,3,figsize=(15,5))
sns.histplot(df["normalized_Rating"], bins=20,kde=True,ax=axes[0])
df["normalized_log_rating"]=np.log1p(df["normalized_Rating"])
sns.histplot(df["normalized_log_rating"], bins=20,kde=True,ax=axes[1])
df["normalized_squared_rating"]=df["normalized_Rating"]**2
sns.histplot(df["normalized_squared_rating"], bins=20,kde=True,ax=axes[2])
plt.tight_layout()
plt.show()