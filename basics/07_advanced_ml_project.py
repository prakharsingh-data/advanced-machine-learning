import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# -------------------------------
# Load Dataset
# -------------------------------
iris = load_iris()

X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = iris.target

print("=" * 60)
print("IRIS FLOWER CLASSIFICATION PROJECT")
print("=" * 60)

print("\nDataset Shape:", X.shape)
print("\nFirst Five Rows:")
print(X.head())

# -------------------------------
# Split Dataset
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -------------------------------
# Models
# -------------------------------
models = {
    "KNN": KNeighborsClassifier(n_neighbors=3),
    "SVM": SVC(kernel="linear", random_state=42),
    "Naive Bayes": GaussianNB(),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

results = []

best_model = None
best_accuracy = 0

print("\n")
print("=" * 60)
print("MODEL RESULTS")
print("=" * 60)

for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print(f"\n{name}")
    print("-" * 40)

    print("Accuracy:", round(accuracy * 100, 2), "%")

    print("\nConfusion Matrix")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report")
    print(classification_report(y_test, predictions))

    results.append({
        "Model": name,
        "Accuracy": round(accuracy * 100, 2)
    })

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model

# -------------------------------
# Summary
# -------------------------------
results_df = pd.DataFrame(results)

print("\n")
print("=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print(results_df)

# -------------------------------
# Predict New Flower
# -------------------------------
sample = [[5.1, 3.5, 1.4, 0.2]]

prediction = best_model.predict(sample)

print("\nBest Model Prediction:")
print(iris.target_names[prediction][0])