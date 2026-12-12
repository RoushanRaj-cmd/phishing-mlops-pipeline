"""Classifier grid search, optional MLflow experiment tracking, and artifact export."""

import os
import sys

from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from networksecurity.entity.artifact_entity import DataTransformationArtifact, ModelTrainerArtifact
from networksecurity.entity.config_entity import ModelTrainerConfig
from networksecurity.exception.exception import NetworkSecurityException
from networksecurity.logging.logger import logging
from networksecurity.utils.main_utils.utils import (
    evaluate_models,
    load_numpy_array_data,
    load_object,
    save_object,
)
from networksecurity.utils.ml_utils.metric.classification_metric import get_classification_score
from networksecurity.utils.ml_utils.model.estimator import NetworkModel


class ModelTrainer:
    """Trains candidate phishing classifiers, logs metrics to MLflow, and exports best estimator."""

    def __init__(
        self,
        model_trainer_config: ModelTrainerConfig,
        data_transformation_artifact: DataTransformationArtifact,
        enable_mlflow: bool = True,
        fast_mode: bool = False,
    ) -> None:
        try:
            self.model_trainer_config = model_trainer_config
            self.data_transformation_artifact = data_transformation_artifact
            self.enable_mlflow = enable_mlflow
            self.fast_mode = fast_mode
        except Exception as exc:
            raise NetworkSecurityException(exc, sys) from exc

    def track_mlflow(
        self, best_model, model_name: str, train_metric, test_metric, x_sample
    ) -> None:
        if not self.enable_mlflow:
            return
        import mlflow
        from mlflow.models.signature import infer_signature

        tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)

        with mlflow.start_run(run_name=model_name):
            mlflow.log_param("best_model", model_name)
            mlflow.log_metrics(
                {
                    "train_f1": train_metric.f1_score,
                    "train_precision": train_metric.precision_score,
                    "train_recall": train_metric.recall_score,
                    "test_f1": test_metric.f1_score,
                    "test_precision": test_metric.precision_score,
                    "test_recall": test_metric.recall_score,
                }
            )
            signature = infer_signature(x_sample, best_model.predict(x_sample))
            mlflow.sklearn.log_model(
                best_model, "model", signature=signature, input_example=x_sample[:1]
            )

    def train_model(self, x_train, y_train, x_test, y_test) -> ModelTrainerArtifact:
        if self.fast_mode:
            models = {
                "Logistic Regression": LogisticRegression(max_iter=500),
                "Random Forest": RandomForestClassifier(n_estimators=32, random_state=42),
            }
            params = {"Logistic Regression": {}, "Random Forest": {"n_estimators": [16, 32]}}
        else:
            models = {
                "Random Forest": RandomForestClassifier(random_state=42),
                "Decision Tree": DecisionTreeClassifier(random_state=42),
                "Gradient Boosting": GradientBoostingClassifier(random_state=42),
                "Logistic Regression": LogisticRegression(max_iter=500),
                "AdaBoost": AdaBoostClassifier(random_state=42),
            }
            params = {
                "Decision Tree": {"criterion": ["gini", "entropy", "log_loss"]},
                "Random Forest": {"n_estimators": [32, 64, 128]},
                "Gradient Boosting": {"learning_rate": [0.1, 0.05], "n_estimators": [64, 128]},
                "Logistic Regression": {},
                "AdaBoost": {"learning_rate": [0.1, 0.5], "n_estimators": [32, 64]},
            }

        model_report = evaluate_models(
            x_train=x_train,
            y_train=y_train,
            x_test=x_test,
            y_test=y_test,
            models=models,
            param=params,
        )
        best_model_name = max(model_report, key=model_report.get)
        best_model = models[best_model_name]

        train_metric = get_classification_score(y_true=y_train, y_pred=best_model.predict(x_train))
        test_metric = get_classification_score(y_true=y_test, y_pred=best_model.predict(x_test))
        self.track_mlflow(best_model, best_model_name, train_metric, test_metric, x_train[:5])

        preprocessor = load_object(self.data_transformation_artifact.transformed_object_file_path)
        network_model = NetworkModel(preprocessor=preprocessor, model=best_model)

        save_object(self.model_trainer_config.trained_model_file_path, obj=network_model)
        save_object("final_model/model.pkl", obj=network_model)

        artifact = ModelTrainerArtifact(
            trained_model_file_path=self.model_trainer_config.trained_model_file_path,
            train_metric_artifact=train_metric,
            test_metric_artifact=test_metric,
        )
        logging.info("Best model '%s' test F1=%.4f", best_model_name, test_metric.f1_score)
        return artifact

    def initiate_model_trainer(self) -> ModelTrainerArtifact:
        try:
            train_arr = load_numpy_array_data(
                self.data_transformation_artifact.transformed_train_file_path
            )
            test_arr = load_numpy_array_data(
                self.data_transformation_artifact.transformed_test_file_path
            )
            x_train, y_train = train_arr[:, :-1], train_arr[:, -1]
            x_test, y_test = test_arr[:, :-1], test_arr[:, -1]
            return self.train_model(x_train, y_train, x_test, y_test)
        except Exception as exc:
            raise NetworkSecurityException(exc, sys) from exc
