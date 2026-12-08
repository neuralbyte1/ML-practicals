from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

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
    path = find_csv("Iris.csv")
    if path is not None:
        return pd.read_csv(path)
    print("Iris.csv not found, using the Iris dataset bundled with scikit-learn\n")
    iris = load_iris(as_frame=True)
    frame = iris.frame.copy()
    frame.columns = ["sepal_length", "sepal_width", "petal_length", "petal_width", "target"]
    frame["Species"] = ["Iris-" + iris.target_names[i] for i in frame.pop("target")]
    return frame


df = load_data()
print(df.head())
print("\nDataset Shape:", df.shape)

X = df[["sepal_length", "sepal_width", "petal_length", "petal_width"]]
y = df["Species"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X_train_scaled, y_train)

y_pred = knn_model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, y_pred) * 100
print("\nAccuracy:", accuracy)

precision = precision_score(y_test, y_pred, average="weighted")
print("Precision:", precision)

recall = recall_score(y_test, y_pred, average="weighted")
print("Recall:", recall)

f1 = f1_score(y_test, y_pred, average="weighted")
print("F1-score:", f1)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(cm)

display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=knn_model.classes_)
display.plot()
plt.title("KNN Classification - Iris Dataset")
show_and_save("ML-11_confusion_matrix.png")
