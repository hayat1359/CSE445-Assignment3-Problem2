"""CSE 445, Problem 2. Each tool returns a dictionary for the local agent.

All accuracies are fractions. A fixed split makes comparisons repeatable.
Only training rows are used to choose features or tune parameters.
"""

import math

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV, StratifiedKFold, cross_val_score, train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


SEED = 42
DATASETS = {"iris": load_iris, "wine": load_wine, "breast_cancer": load_breast_cancer}


def _load(dataset_name):
    name = str(dataset_name).lower().strip()
    if name not in DATASETS:
        raise ValueError("dataset_name must be iris, wine or breast_cancer.")
    return name, DATASETS[name]()


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _split(data, test_size=0.2):
    if not _number(test_size) or not 0 < test_size < 1:
        raise ValueError("test_size must be a fraction between 0 and 1. Try 0.2.")
    x, xt, y, yt = train_test_split(
        data.data, data.target, test_size=test_size, stratify=data.target,
        random_state=SEED,
    )
    if np.bincount(y, minlength=len(data.target_names)).min() < 5:
        raise ValueError("Five folds need 5 training examples per class. Use test_size=0.2.")
    return x, xt, y, yt


def _folds():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def load_dataset_summary(dataset_name):
    """Count rows, features, missing values and examples in each class."""
    name, data = _load(dataset_name)
    frame = pd.DataFrame(data.data, columns=data.feature_names)
    return {
        "dataset": name,
        "n_samples": len(frame),
        "n_features": len(frame.columns),
        "feature_names": list(map(str, frame.columns)),
        "classes": list(map(str, data.target_names)),
        "class_counts": np.bincount(data.target).tolist(),
        "missing_values": int(frame.isna().sum().sum() + pd.isna(data.target).sum()),
    }


def _classifier(model_type):
    # Fitting the scaler inside the pipeline keeps each validation fold unseen.
    if model_type == "decision_tree":
        return DecisionTreeClassifier(max_depth=4, random_state=SEED)
    if model_type == "random_forest":
        return RandomForestClassifier(n_estimators=50, random_state=SEED)
    if model_type == "logistic_regression":
        estimator = LogisticRegression(max_iter=1000, random_state=SEED)
    elif model_type == "svc":
        estimator = SVC(random_state=SEED)
    else:
        raise ValueError("model_type must be decision_tree, random_forest, logistic_regression or svc.")
    return Pipeline([("scale", StandardScaler()), ("model", estimator)])


def train_sklearn_model(dataset_name, model_type, test_size=0.2):
    """Run five-fold CV on the training rows and score the refitted model once."""
    name, data = _load(dataset_name)
    x, xt, y, yt = _split(data, test_size)
    kind = str(model_type).lower().strip()
    model = _classifier(kind)
    scores = cross_val_score(model, x, y, cv=_folds(), scoring="accuracy", error_score="raise")
    model.fit(x, y)
    return {
        "dataset": name, "model": kind,
        "fold_scores": scores.tolist(),
        "cv_mean_accuracy": float(scores.mean()),
        "cv_std": float(scores.std()),
        "test_accuracy": float(model.score(xt, yt)),
    }


def tune_model(dataset_name, model_type):
    """Find the best SVC or decision tree settings by grid search."""
    name, data = _load(dataset_name)
    x, xt, y, yt = _split(data)
    kind = str(model_type).lower().strip()
    if kind == "svc":
        grid = [
            {"model__kernel": ["linear"], "model__C": [0.1, 1, 10]},
            {"model__kernel": ["rbf"], "model__C": [0.1, 1, 10],
             "model__gamma": ["scale", 0.1, 1]},
        ]
    elif kind == "decision_tree":
        grid = {"max_depth": [2, 4, 8, None], "min_samples_leaf": [1, 2, 4]}
    else:
        raise ValueError("For tuning, model_type must be svc or decision_tree.")
    search = GridSearchCV(_classifier(kind), grid, cv=_folds(), scoring="accuracy", error_score="raise")
    search.fit(x, y)
    return {
        "dataset": name, "model": kind, "best_params": search.best_params_,
        "cv_mean_accuracy": float(search.best_score_),
        "cv_std": float(search.cv_results_["std_test_score"][search.best_index_]),
        "test_accuracy": float(search.score(xt, yt)),
    }


def reduce_features(dataset_name, method, n_features=2):
    """Compare PCA components with a forward selection of original columns."""
    name, data = _load(dataset_name)
    x, xt, y, yt = _split(data)
    method = str(method).lower().strip()
    if method not in ("pca", "sequential"):
        raise ValueError("method must be pca or sequential.")
    limit = x.shape[1] - 1 if method == "sequential" else x.shape[1]
    if type(n_features) is not int or not 1 <= n_features <= limit:
        raise ValueError(f"n_features must be an integer from 1 to {limit}. Try 2.")

    if method == "pca":
        reducer = PCA(n_components=n_features, random_state=SEED)
        steps = [("scale", StandardScaler()), ("pca", reducer)]
    else:
        # The selector uses its own scaling inside each of its five folds.
        reducer = SequentialFeatureSelector(
            _classifier("logistic_regression"), n_features_to_select=n_features,
            direction="forward", cv=_folds(), scoring="accuracy",
        )
        steps = [("select", reducer), ("scale", StandardScaler())]
    steps.append(("model", LogisticRegression(max_iter=1000, random_state=SEED)))
    model = Pipeline(steps)
    model.fit(x, y)
    result = {
        "dataset": name, "method": method, "n_features": n_features,
        "test_accuracy": float(model.score(xt, yt)),
    }
    if method == "pca":
        result["explained_variance_ratio"] = reducer.explained_variance_ratio_.tolist()
    else:
        result["selected_features"] = np.asarray(data.feature_names)[reducer.get_support()].tolist()
    return result


def _train_network(dataset_name, hidden_dim, epochs, lr, *, deep=False,
                   dropout=0.0, scheduler=None, input_dim=None):
    """Fit a full-batch classifier. Both networks use the same split and scaling."""
    name, data = _load(dataset_name)
    x, xt, y, yt = _split(data)
    width = x.shape[1]
    if input_dim is not None and (type(input_dim) is not int or input_dim != width):
        raise ValueError(f"Shape mismatch. Expected {width} features for {name}. "
                         f"Set input_dim={width} or omit it.")
    if type(hidden_dim) is not int or not 1 <= hidden_dim <= 1024:
        raise ValueError("hidden_dim must be an integer from 1 to 1024. Try 32.")
    if type(epochs) is not int or not 1 <= epochs <= 1000:
        raise ValueError("epochs must be an integer from 1 to 1000. Try 50.")
    if not _number(lr) or not 0 < lr <= 1:
        raise ValueError("lr must be greater than 0 and at most 1. Try 0.01.")
    if not _number(dropout) or not 0 <= dropout < 1:
        raise ValueError("dropout must be at least 0 and below 1. Try 0.3.")
    if deep and scheduler not in ("step", "cosine"):
        raise ValueError("scheduler must be step or cosine.")

    # Load PyTorch only when a neural network is requested.
    import torch
    from torch import nn

    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    scaler = StandardScaler().fit(x)
    x = torch.tensor(scaler.transform(x), dtype=torch.float32, device=device)
    xt = torch.tensor(scaler.transform(xt), dtype=torch.float32, device=device)
    y = torch.tensor(y, dtype=torch.long, device=device)
    yt = torch.tensor(yt, dtype=torch.long, device=device)

    layers = []
    widths = [hidden_dim, max(1, hidden_dim // 2)] if deep else [hidden_dim]
    for units in widths:
        layers.append(nn.Linear(width, units))
        if deep:
            layers.append(nn.BatchNorm1d(units))
        layers.append(nn.ReLU())
        if deep:
            layers.append(nn.Dropout(dropout))
        width = units
    layers.append(nn.Linear(width, len(data.target_names)))
    model = nn.Sequential(*layers).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    schedule = None
    if scheduler == "step":
        schedule = torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, epochs // 3), gamma=0.5)
    elif scheduler == "cosine":
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        if not torch.isfinite(loss).item():
            raise FloatingPointError("NaN or infinite loss. Reduce lr and try again.")
        loss.backward()
        optimizer.step()
        if schedule is not None:
            schedule.step()

    # Evaluation mode disables dropout and uses batch norm's saved statistics.
    model.eval()
    with torch.no_grad():
        final_loss = criterion(model(x), y)
        if not torch.isfinite(final_loss).item():
            raise FloatingPointError("NaN or infinite loss. Reduce lr and try again.")
        predictions = model(xt).argmax(dim=1)
        accuracy = (predictions == yt).double().mean().item()
    return {
        "dataset": name, "model": "deep_mlp" if deep else "mlp",
        "framework": "PyTorch", "device": device, "hidden_dim": hidden_dim,
        "epochs": epochs, "lr": lr, "dropout": dropout, "scheduler": scheduler,
        "final_lr": optimizer.param_groups[0]["lr"],
        "final_loss": final_loss.item(), "test_accuracy": accuracy,
    }


def train_pytorch_mlp(dataset_name, hidden_dim=32, epochs=50, lr=0.01):
    """Train the baseline network with one hidden layer."""
    return _train_network(dataset_name, hidden_dim, epochs, lr)


def train_deep_model(dataset_name, hidden_dim=64, epochs=50, lr=0.01,
                     dropout=0.3, scheduler="step", input_dim=None):
    """Train two hidden layers with batch normalization and dropout."""
    return _train_network(dataset_name, hidden_dim, epochs, lr, deep=True,
                          dropout=dropout, scheduler=scheduler, input_dim=input_dim)


AVAILABLE_TOOLS = {
    "load_dataset_summary": load_dataset_summary,
    "train_sklearn_model": train_sklearn_model,
    "train_pytorch_mlp": train_pytorch_mlp,
    "tune_model": tune_model,
    "reduce_features": reduce_features,
    "train_deep_model": train_deep_model,
}
