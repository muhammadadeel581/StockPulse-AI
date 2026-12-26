import runpy
import mlflow
from sklearn.metrics import (accuracy_score, mean_absolute_error,
                             roc_auc_score)

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("RetailIQ")

d = runpy.run_path("src/train_demand.py")
with mlflow.start_run(run_name="demand_forecast"):
    mlflow.log_param("model", "RandomForest")
    mlflow.log_metric("MAE", mean_absolute_error(
        d["test"]["units_sold"], d["pred"]))

r = runpy.run_path("src/train_risk.py")
with mlflow.start_run(run_name="delay_risk"):
    mlflow.log_param("model", "LogisticRegression")
    mlflow.log_metric("accuracy", accuracy_score(
        r["y_test"], r["model"].predict(r["X_test"])))
    mlflow.log_metric("roc_auc", roc_auc_score(r["y_test"], r["prob"]))

with mlflow.start_run(run_name="fruit_cnn_colab"):
    mlflow.log_param("model", "MobileNetV2")
    mlflow.log_metric("test_accuracy", 0.989)

print("Runs logged")