from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(exist_ok=True)


def find_csv(file_name):
    for folder in (BASE_DIR, BASE_DIR / "data", Path.cwd()):
        if folder.is_dir():
            for candidate in folder.glob("*.csv"):
                if candidate.name.lower() == file_name.lower():
                    return candidate
    return None


def show_and_save(file_name):
    plt.tight_layout()
    plt.savefig(OUT_DIR / file_name, dpi=120)
    plt.show()


def load_data():
    path = find_csv("IRIS.csv")
    if path is not None:
        return pd.read_csv(path)
    print("IRIS.csv not found, using the Iris dataset bundled with scikit-learn\n")
    iris = load_iris(as_frame=True)
    frame = iris.frame.copy()
    frame.columns = ["sepal_length", "sepal_width", "petal_length", "petal_width", "target"]
    frame["species"] = ["Iris-" + iris.target_names[i] for i in frame.pop("target")]
    return frame


df = load_data()
print(df.head())

feature_names = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
X = df[feature_names]
y = df["species"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)

y_pred = knn.predict(X_test_scaled)

accuracy = accuracy_score(y_test, y_pred)
print("\nKNN Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

new_flower = pd.DataFrame([[6.0, 2.9, 4.5, 1.5]], columns=feature_names)
new_flower_prediction = knn.predict(scaler.transform(new_flower))
print("\nNew flower measurements:", new_flower.iloc[0].tolist())
print("Predicted species for new flower:", new_flower_prediction[0])

colors = {"Iris-setosa": "red", "Iris-versicolor": "green", "Iris-virginica": "blue"}
plt.figure(figsize=(8, 6))

for species in df["species"].unique():
    subset = df[df["species"] == species]
    plt.scatter(
        subset["petal_length"],
        subset["petal_width"],
        color=colors.get(species, "gray"),
        label=species,
        s=60,
    )

plt.scatter(
    new_flower["petal_length"],
    new_flower["petal_width"],
    color="black",
    marker="*",
    s=300,
    label="New Flower",
)

plt.xlabel("petal_length")
plt.ylabel("petal_width")
plt.title("Iris Flower Classification using KNN=5")
plt.legend()
plt.grid(True)
show_and_save("ML-9_knn_iris.png")
