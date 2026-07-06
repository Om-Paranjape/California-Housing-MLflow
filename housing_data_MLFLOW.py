import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np

from urllib.parse import urlparse

from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)
from sklearn.model_selection import train_test_split, GridSearchCV
from mlflow.models import infer_signature

# -------------------------------
# Set MLflow Tracking URI
# -------------------------------

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("California Housing Prediction")

# -------------------------------
# Load Dataset
# -------------------------------

housing = fetch_california_housing()

data = pd.DataFrame(
    housing.data,
    columns=housing.feature_names
)

data["price"] = housing.target

# -------------------------------
# Features & Target
# -------------------------------

X = data.drop(columns=["price"])
y = data["price"]

# -------------------------------
# Train Test Split
# -------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# -------------------------------
# Hyperparameter Grid
# -------------------------------

param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [5, 10, 15],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4]
}

# -------------------------------
# Hyperparameter Tuning Function
# -------------------------------

def hyperparameter_tuning(X_train, y_train, param_grid):

    rf = RandomForestRegressor(random_state=42)

    grid_search = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        cv=3,
        scoring="neg_mean_squared_error",
        n_jobs=-1,
        verbose=2
    )

    print("Starting Grid Search...")

    grid_search.fit(X_train, y_train)

    print("Grid Search Completed!")

    return grid_search

# -------------------------------
# MLflow Run
# -------------------------------

with mlflow.start_run():

    grid_search = hyperparameter_tuning(
        X_train,
        y_train,
        param_grid
    )

    best_model = grid_search.best_estimator_

    y_pred = best_model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    # Log all best parameters
    mlflow.log_params(grid_search.best_params_)

    # Log metrics
    mlflow.log_metric("mse", mse)
    mlflow.log_metric("rmse", rmse)
    mlflow.log_metric("mae", mae)
    mlflow.log_metric("r2_score", r2)

    # Model Signature
    signature = infer_signature(X_test, y_pred)

    tracking_url_type_store = urlparse(
        mlflow.get_tracking_uri()
    ).scheme

    if tracking_url_type_store != "file":

        mlflow.sklearn.log_model(
            sk_model=best_model,
            artifact_path="model",
            registered_model_name="Best Random Forest Model",
            signature=signature
        )

    else:

        mlflow.sklearn.log_model(
            sk_model=best_model,
            artifact_path="model",
            signature=signature
        )

    print("\n==============================")
    print("Best Hyperparameters")
    print(grid_search.best_params_)
    print("==============================")
    print(f"MSE  : {mse:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"MAE  : {mae:.4f}")
    print(f"R²   : {r2:.4f}")