DSV_1_PR — Code Only
import pandas as pd
import numpy as np
df=pd.read_csv('Churn_Modelling.csv')
print(df)
df.head()
df.tail()
(df.describe())
df.info()
print(df.shape)
print(df.duplicated().sum())
print(df.duplicated().any())
print(df.duplicated().all())
df.isnull()
df.isnull().sum()
df['Age'].dtype
df['Age'] = df['Age'].astype(float)
df['Age'].dtype

print("Original Data Types:")
print(df.dtypes)
df['CustomerId'] = df['CustomerId'].astype(str)
cols_to_category = ['HasCrCard', 'IsActiveMember', 'Exited', 'Geography', 'Gender']
for col in cols_to_category:
df[col] = df[col].astype('category')
print("\nUpdated Data Types:")
print(df.dtypes)
from sklearn.preprocessing import MinMaxScaler
import pandas as pd
scaler = MinMaxScaler()
numerical_cols = ['CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'EstimatedSalary']
df[numerical_cols] = scaler.fit_transform(df[numerical_cols])
print("\nNormalized Data (first 5 rows):")
print(df.head())
df = df.drop(['RowNumber', 'Surname', 'CustomerId'], axis=1)
df['Gender'] = df['Gender'].map({'Female': 0, 'Male': 1})
df = pd.get_dummies(df, columns=['Geography'], drop_first=True)
dummy_cols = [col for col in df.columns if 'Geography_' in col]
df[dummy_cols] = df[dummy_cols].astype(int)
df.head()
df.axes
df.sample()