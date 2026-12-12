"""Schema column count checks and two-sample Kolmogorov-Smirnov drift detection."""

import os
import sys

import pandas as pd
from scipy.stats import ks_2samp

from networksecurity.constant.training_pipeline import SCHEMA_FILE_PATH
from networksecurity.entity.artifact_entity import DataIngestionArtifact, DataValidationArtifact
from networksecurity.entity.config_entity import DataValidationConfig
from networksecurity.exception.exception import NetworkSecurityException
from networksecurity.logging.logger import logging
from networksecurity.utils.main_utils.utils import read_yaml_file, write_yaml_file


class DataValidation:
    """Validates train/test splits against schema.yaml and logs per-feature KS drift reports."""

    def __init__(
        self,
        data_ingestion_artifact: DataIngestionArtifact,
        data_validation_config: DataValidationConfig,
    ) -> None:
        try:
            self.data_ingestion_artifact = data_ingestion_artifact
            self.data_validation_config = data_validation_config
            self._schema_config = read_yaml_file(SCHEMA_FILE_PATH)
        except Exception as exc:
            raise NetworkSecurityException(exc, sys) from exc

    @staticmethod
    def read_data(file_path: str) -> pd.DataFrame:
        try:
            return pd.read_csv(file_path)
        except Exception as exc:
            raise NetworkSecurityException(exc, sys) from exc

    def validate_number_of_columns(self, dataframe: pd.DataFrame) -> bool:
        try:
            expected_columns = len(self._schema_config.get("columns", []))
            actual_columns = len(dataframe.columns)
            logging.info(
                "Schema expects %d columns; dataframe has %d.", expected_columns, actual_columns
            )
            return actual_columns == expected_columns
        except Exception as exc:
            raise NetworkSecurityException(exc, sys) from exc

    def detect_dataset_drift(
        self, base_df: pd.DataFrame, current_df: pd.DataFrame, threshold: float = 0.05
    ) -> bool:
        try:
            status = True
            report = {}
            for column in base_df.columns:
                ks = ks_2samp(base_df[column], current_df[column])
                drift_found = bool(ks.pvalue < threshold)
                if drift_found:
                    status = False
                report[column] = {"p_value": float(ks.pvalue), "drift_status": drift_found}

            drift_path = self.data_validation_config.drift_report_file_path
            os.makedirs(os.path.dirname(drift_path), exist_ok=True)
            write_yaml_file(file_path=drift_path, content=report, replace=True)
            return status
        except Exception as exc:
            raise NetworkSecurityException(exc, sys) from exc

    def initiate_data_validation(self) -> DataValidationArtifact:
        try:
            train_df = self.read_data(self.data_ingestion_artifact.trained_file_path)
            test_df = self.read_data(self.data_ingestion_artifact.test_file_path)

            train_ok = self.validate_number_of_columns(train_df)
            test_ok = self.validate_number_of_columns(test_df)
            if not (train_ok and test_ok):
                raise ValueError(
                    "Train/test dataset column count does not match data_schema/schema.yaml."
                )

            no_drift = self.detect_dataset_drift(base_df=train_df, current_df=test_df)

            os.makedirs(
                os.path.dirname(self.data_validation_config.valid_train_file_path), exist_ok=True
            )
            train_df.to_csv(
                self.data_validation_config.valid_train_file_path, index=False, header=True
            )
            test_df.to_csv(
                self.data_validation_config.valid_test_file_path, index=False, header=True
            )

            return DataValidationArtifact(
                validation_status=no_drift,
                valid_train_file_path=self.data_validation_config.valid_train_file_path,
                valid_test_file_path=self.data_validation_config.valid_test_file_path,
                invalid_train_file_path=None,
                invalid_test_file_path=None,
                drift_report_file_path=self.data_validation_config.drift_report_file_path,
            )
        except Exception as exc:
            raise NetworkSecurityException(exc, sys) from exc
