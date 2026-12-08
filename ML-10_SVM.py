from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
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
    path = find_csv("emails.csv")
    if path is not None:
        return pd.read_csv(path)
    print("emails.csv not found, using synthetic stand-in data\n")
    rng = np.random.default_rng(42)
    size = 1500
    words = 100
    labels = rng.binomial(1, 0.3, size)
    base_rate = rng.uniform(0.2, 2.0, words)
    spam_boost = np.zeros(words)
    spam_boost[:25] = rng.uniform(0.5, 2.5, 25)
    rates = base_rate + np.outer(labels, spam_boost)
    counts = rng.poisson(rates)
    frame = pd.DataFrame(counts, columns=[f"word_{i}" for i in range(words)])
    frame.insert(0, "Email No.", [f"Email {i + 1}" for i in range(size)])
    frame["Prediction"] = labels
    return frame


df = load_data()
print(df.head())
print("\nDataset Shape:", df.shape)

df = df.drop(columns=["Email No."])

X = df.drop(columns=["Prediction"])
y = df["Prediction"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

svm_model = LinearSVC(C=1.0, max_iter=5000, random_state=42)
svm_model.fit(X_train_scaled, y_train)

y_pred = svm_model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, y_pred) * 100
print("\nAccuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(cm)

display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Not Spam", "Spam"])
display.plot(cmap="Blues")
plt.title("Linear SVM - Confusion Matrix")
show_and_save("ML-10_svm_confusion_matrix.png")

plt.figure(figsize=(10, 4))
plt.scatter(range(len(y_test)), y_test, label="Actual", marker="o")
plt.scatter(range(len(y_pred)), y_pred, label="Predicted", marker="x")
plt.xlabel("Test Email Number")
plt.ylabel("Class (Spam / Not Spam)")
plt.title("Linear SVM - Spam Classification")
plt.legend()
show_and_save("ML-10_svm_actual_vs_predicted.png")
