import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.read_csv("data/deliveries.csv")
X = df[["vendor", "quantity", "distance_km"]]
y = df["delayed"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

prep = ColumnTransformer([
    ("vendor", OneHotEncoder(), ["vendor"]),
    ("num", StandardScaler(), ["quantity", "distance_km"])])
model = Pipeline([("prep", prep), ("clf", LogisticRegression())])
model.fit(X_train, y_train)

prob = model.predict_proba(X_test)[:, 1]
print("Accuracy:", round(accuracy_score(y_test, model.predict(X_test)), 2))
print("ROC AUC:", round(roc_auc_score(y_test, prob), 2))

joblib.dump(model, "models/risk_model.pkl")
print("Model saved")