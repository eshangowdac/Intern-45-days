import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

from sklearn.datasets import load_diabetes, load_breast_cancer, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Create output folder
os.makedirs("outputs", exist_ok=True)


# 1. REGRESSION
print("\n========== REGRESSION ==========")

data = load_diabetes(as_frame=True)
X = data.data
y = data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("Model: Linear Regression")
print("MAE:", round(mean_absolute_error(y_test, predictions), 2))
print("MSE:", round(mean_squared_error(y_test, predictions), 2))
print("R2 Score:", round(r2_score(y_test, predictions), 3))

plt.figure(figsize=(7, 5))
plt.scatter(y_test, predictions, color="blue")
plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Regression Results")
plt.grid()
plt.savefig("outputs/regression_results.png")
plt.show()
plt.close()


# 2. CLASSIFICATION
print("\n========== CLASSIFICATION ==========")

data = load_breast_cancer(as_frame=True)
X = data.data
y = data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42,
    stratify=y
)

classifier = RandomForestClassifier(
    n_estimators=100, random_state=42
)

classifier.fit(X_train, y_train)
predictions = classifier.predict(X_test)

print("Model: Random Forest Classifier")
print("Accuracy:", round(
    accuracy_score(y_test, predictions) * 100, 2
), "%")

print("\nClassification Report:")
print(classification_report(
    y_test, predictions,
    target_names=data.target_names
))

cm = confusion_matrix(y_test, predictions)

plt.figure(figsize=(7, 5))
plt.imshow(cm, cmap="Blues")
plt.title("Classification Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.xticks([0, 1], data.target_names)
plt.yticks([0, 1], data.target_names)

for (i, j), value in np.ndenumerate(cm):
    plt.text(j, i, str(value), ha="center", va="center")

plt.savefig("outputs/classification_confusion_matrix.png")
plt.show()
plt.close()


# 3. K-MEANS CLUSTERING
print("\n========== K-MEANS CLUSTERING ==========")

data = load_wine(as_frame=True)
X = data.data

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(X_scaled)

print("Number of clusters:", 3)
print("Samples in each cluster:")
print(pd.Series(clusters).value_counts().sort_index())


# 4. PCA
print("\n========== PCA ==========")

pca = PCA(n_components=2)
reduced_data = pca.fit_transform(X_scaled)

print("Original features:", X.shape[1])
print("Reduced features:", reduced_data.shape[1])

variance = sum(pca.explained_variance_ratio_) * 100

print("Explained variance:", round(variance, 2), "%")


# K-MEANS AND PCA GRAPH
plt.figure(figsize=(8, 6))

plt.scatter(
    reduced_data[:, 0],
    reduced_data[:, 1],
    c=clusters,
    cmap="viridis",
    s=50
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("K-Means Clustering with PCA")
plt.colorbar(label="Cluster")
plt.grid()

plt.savefig("outputs/kmeans_pca_clusters.png")
plt.show()
plt.close()


print("\nAll ML tasks completed successfully!")
print("All graphs saved in the outputs folder.")