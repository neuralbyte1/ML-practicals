DSV_8_PR — Code Only
Code cells/source only • notebook outputs and rendered results excluded
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
air = pd.read_csv("AirQuality.csv", sep=';')
heart = pd.read_csv("heart.csv")
air = air.dropna(axis=1, how='all')
print("Air Quality Dataset:")
print(air.head())
print("\nHeart Disease Dataset:")
print(heart.head())
air = air.drop_duplicates()
heart = heart.drop_duplicates()
air = air.replace(-200, np.nan)
for col in air.columns:
if col not in ['Date', 'Time']:
air[col] = (
air[col]
.astype(str)
.str.replace(',', '.', regex=False)
)
air[col] = pd.to_numeric(air[col], errors='coerce')
for col in air.select_dtypes(include=np.number).columns:
air[col] = air[col].fillna(air[col].median())
for col in heart.select_dtypes(include=np.number).columns:
heart[col] = heart[col].fillna(heart[col].median())
print("\nCleaned Air Quality Dataset:")
print(air.head())
print("\nCleaned Heart Disease Dataset:")
print(heart.head())
encoder = LabelEncoder()
categorical_columns = heart.select_dtypes(
include='object'
).columns
for col in categorical_columns:
heart[col] = encoder.fit_transform(
heart[col].astype(str)
)
features_to_scale = [
'Age',
'RestingBP',
'Cholesterol',
'FastingBS',
'MaxHR',
'Oldpeak'
]
scaler = StandardScaler()
heart[features_to_scale] = scaler.fit_transform(
heart[features_to_scale]
)
print("\nTransformed Heart Disease Dataset:")
print(heart.head())
air = air.replace([np.inf, -np.inf], np.nan)
heart = heart.replace([np.inf, -np.inf], np.nan)
for col in air.select_dtypes(include=np.number).columns:
air[col] = air[col].fillna(air[col].median())
for col in heart.select_dtypes(include=np.number).columns:
heart[col] = heart[col].fillna(heart[col].median())
print("\nAir Quality Dataset after Error Correction:")
print(air.head())
print("\nHeart Disease Dataset after Error Correction:")
print(heart.head())
air['ID'] = range(1, len(air) + 1)
heart['ID'] = range(1, len(heart) + 1)
merged_data = pd.merge(
air,
heart,
on='ID',
how='inner'
)
print("\nIntegrated Dataset:")
print(merged_data.head())
X = merged_data.drop(
['HeartDisease', 'Date', 'Time', 'ID'],
axis=1,
errors='ignore'
)
y = merged_data['HeartDisease']
X = X.apply(pd.to_numeric, errors='coerce')
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(X.median())
X_scaler = StandardScaler()
X_scaled = pd.DataFrame(X_scaler.fit_transform(X), columns=X.columns)
y = y.astype(int)
print("\nTarget Values:")
print(y.head(10).values)
X_train, X_test, y_train, y_test = train_test_split(
X_scaled,
y,
test_size=0.2,
random_state=42,
stratify=y
)
model = LogisticRegression(max_iter=5000)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("\nActual Values:")
print(y_test.values[:20])
print("\nPredicted Values:")
print(y_pred[:20])
print("\nAccuracy:")
print(accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))