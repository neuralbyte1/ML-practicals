Experiment 13:- Decision tree Pruning
Dataset:- Customer Purchase Dataset
CODE:- 
import pandas as pd 
import matplotlib.pyplot as plt 
from sklearn.tree import plot_tree 
from sklearn.model_selection import train_test_split 
from sklearn.tree import DecisionTreeClassifier, export_text 
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("loan.csv") 
print(df.head())

df["gender"] = df["gender"].map({"Male": 0, "Female": 1}) 
df["loan_status"] = df["loan_status"].map({"Denied": 0, "Approved": 1})

X = df[["age", "income", "gender"]] 
y = df["loan_status"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

tree_before = DecisionTreeClassifier(random_state=42) 
tree_before.fit(X_train, y_train) 
y_pred_before = tree_before.predict(X_test) 
accuracy_before = accuracy_score(y_test, y_pred_before) * 100 
print("Accuracy Before Pruning:",round(accuracy_before, 2), "%")

tree_after = DecisionTreeClassifier(max_depth=3, min_samples_leaf=5, random_state=42) 
tree_after.fit(X_train, y_train) 
y_pred_after = tree_after.predict(X_test) 
accuracy_after = accuracy_score(y_test, y_pred_after) * 100 
print("Accuracy After Pruning:",round(accuracy_after, 2), "%") 
print("\nClassification Report After Pruning:") 
print(classification_report(y_test, y_pred_after))

rules = export_text(tree_after, feature_names=["age", "income", "gender"]) print("\nClassification Rules After Pruning:") 
print(rules)

plt.figure(figsize=(14, 6)) 
plot_tree(tree_before, feature_names=["age", "income", "gender"], class_names=["Denied", "Approved"], filled=True, rounded=True)
 plt.title("Decision Tree Before Pruning") 
plt.show()

plt.figure(figsize=(10, 5)) 
plot_tree(tree_after, feature_names=["age", "income", "gender"], class_names=["Denied", "Approved"], filled=True, rounded=True) 
plt.title("Decision Tree After Pruning") 
plt.show()
