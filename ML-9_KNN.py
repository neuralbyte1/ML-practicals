Experiment 9:- K-Nearest Neighbor (KNN)
Dataset:- Iris Dataset
CODE:-
import pandas as pd 
import matplotlib.pyplot as plt 
from sklearn.model_selection import train_test_split 
from sklearn.preprocessing import StandardScaler 
from sklearn.neighbors import KNeighborsClassifier 
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

df = pd.read_csv("IRIS.csv") 
print(df.head())

X = df[['sepal_length', 'sepal_width', 'petal_length', 'petal_width']] 
y = df['species']

X_train, X_test, y_train, y_test = train_test_split (X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler() 
X_train = scaler.fit_transform(X_train) 
X_test = scaler.transform(X_test)

knn = KNeighborsClassifier(n_neighbors=5)

knn.fit(X_train, y_train)

y_pred = knn.predict(X_test)

accuracy = accuracy_score(y_test, y_pred) 
print("KNN Accuracy:", accuracy)

print("Classification Report:") 
print(classification_report(y_test, y_pred))

print("Confusion Matrix:") 
print(confusion_matrix(y_test, y_pred))

colors = {"Iris-setosa": "red", "Iris-versicolor": "green", "Iris-virginica": "blue"} plt.figure(figsize=(8, 6))

for species in df['species'].unique(): 
data = df[df['species'] == species] 
plt.scatter(data['petal_length'], data['petal_width'], color=colors[species], label=species, s=60)

plt.scatter(new_flower[0][2], new_flower[0][3], color="black", marker="*", s=300, label="New Flower")

plt.xlabel("petal_length") 
plt.ylabel("petal_width") 
plt.title("Iris Flower Classification using KNN=5") 
plt.legend() 
plt.grid(True) 
plt.show()
