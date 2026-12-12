"""Serialization, YAML I/O, and GridSearchCV F1 model evaluation helpers."""

import os
import pickle
import sys

import numpy as np
import yaml
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV

from networksecurity.exception.exception import NetworkSecurityException
from networksecurity.logging.logger import logging


def read_yaml_file(file_path: str) -> dict:
    try:
        with open(file_path, "rb") as yaml_file:
            return yaml.safe_load(yaml_file)
    except Exception as exc:
        raise NetworkSecurityException(exc, sys) from exc


def write_yaml_file(file_path: str, content: object, replace: bool = False) -> None:
    try:
        if replace and os.path.exists(file_path):
            os.remove(file_path)
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as file:
            yaml.dump(content, file)
    except Exception as exc:
        raise NetworkSecurityException(exc, sys) from exc


def save_numpy_array_data(file_path: str, array: np.ndarray) -> None:
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "wb") as file_obj:
            np.save(file_obj, array)
    except Exception as exc:
        raise NetworkSecurityException(exc, sys) from exc


def load_numpy_array_data(file_path: str) -> np.ndarray:
    try:
        with open(file_path, "rb") as file_obj:
            return np.load(file_obj)
    except Exception as exc:
        raise NetworkSecurityException(exc, sys) from exc


def save_object(file_path: str, obj: object) -> None:
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "wb") as file_obj:
            pickle.dump(obj, file_obj)
        logging.info("Saved object to %s", file_path)
    except Exception as exc:
        raise NetworkSecurityException(exc, sys) from exc


def load_object(file_path: str) -> object:
    try:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Artifact not found: {file_path}")
        with open(file_path, "rb") as file_obj:
            return pickle.load(file_obj)
    except Exception as exc:
        raise NetworkSecurityException(exc, sys) from exc


def evaluate_models(x_train, y_train, x_test, y_test, models: dict, param: dict) -> dict:
    """Tune each candidate classifier with GridSearchCV and rank by test F1 score."""
    try:
        report = {}
        for name, model in models.items():
            grid = param.get(name, {})
            if grid:
                gs = GridSearchCV(model, grid, cv=3, scoring="f1", n_jobs=-1)
                gs.fit(x_train, y_train)
                model.set_params(**gs.best_params_)
            model.fit(x_train, y_train)
            y_test_pred = model.predict(x_test)
            report[name] = float(f1_score(y_test, y_test_pred))
        return report
    except Exception as exc:
        raise NetworkSecurityException(exc, sys) from exc
