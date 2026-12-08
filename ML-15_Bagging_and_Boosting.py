Experiment 15:- Bagging and Boosting
Dataset:- Titanic Survival Dataset
CODE:-
import pandas as pd 
import matplotlib.pyplot as plt 
from sklearn.model_selection import train_test_split 
from sklearn.tree import DecisionTreeClassifier 
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier 
from sklearn.metrics import accuracy_score

df = pd.read_csv("titanic.csv") 
print(df.head())

X = df[["Age", "Sex", "Pclass"]] 
y = df["Survived"]

X = X.copy() 
X["Age"] = X["Age"].fillna(X["Age"].mean())

X["Sex"] = X["Sex"].map({"male": 0,"female": 1})

X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=42, stratify=y)

decision_tree = DecisionTreeClassifier(random_state=42) 
decision_tree.fit(X_train, y_train) 
y_pred_tree = decision_tree.predict(X_test) 
accuracy_tree = accuracy_score(y_test, y_pred_tree) * 100 
print("\nDecision Tree Accuracy:", round(accuracy_tree, 2), "%")

bagging = BaggingClassifier( estimator=DecisionTreeClassifier(random_state=42), n_estimators=10, random_state=42) 
bagging.fit(X_train, y_train) 
y_pred_bagging = bagging.predict(X_test) 
accuracy_bagging = accuracy_score(y_test, y_pred_bagging) * 100 
print("Bagging Accuracy:", round(accuracy_bagging, 2), "%")

random_forest = RandomForestClassifier(n_estimators=100, random_state=42) random_forest.fit(X_train, y_train) 
y_pred_rf = random_forest.predict(X_test) 
accuracy_rf = accuracy_score(y_test, y_pred_rf) * 100 
print("Random Forest Accuracy:", round(accuracy_rf, 2), "%")

models = ["Decision Tree","Bagging","Random Forest"] 
accuracies = [accuracy_tree, accuracy_bagging, accuracy_rf]

plt.figure(figsize=(8, 5)) 
plt.bar(models, accuracies) 
plt.xlabel("Models") 
plt.ylabel("Accuracy (%)") 
plt.title("Comparison of Classification Models") 
plt.ylim(0, 100) 
plt.grid(axis="y") 
plt.show()
