from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


X, y = load_breast_cancer(return_X_y=True)


X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, random_state=42)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42)


models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42)
}


for name, model in models.items():
    model.fit(X_train, y_train)

    val = accuracy_score(y_val, model.predict(X_val))
    cv = cross_val_score(model, X_train, y_train, cv=5).mean()

    print(name)
    print("Validation Accuracy:", val)
    print("Cross Validation:", cv)


best = max(models.values(),
           key=lambda m: accuracy_score(y_val, m.predict(X_val)))

print("Test Accuracy:",
      accuracy_score(y_test, best.predict(X_test)))