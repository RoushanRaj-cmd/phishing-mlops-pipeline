"""Data ingestion supporting MongoDB collections or local CSV fallback."""

import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split

from networksecurity.entity.artifact_entity import DataIngestionArtifact
from networksecurity.entity.config_entity import DataIngestionConfig
from networksecurity.exception.exception import NetworkSecurityException
from networksecurity.logging.logger import logging

load_dotenv()

DEFAULT_LOCAL_CSV = Path("Network_Data/phisingData.csv")


class DataIngestion:
    """Ingests phishing URL feature data from MongoDB or a local CSV file."""

    def __init__(
        self,
        data_ingestion_config: DataIngestionConfig,
        local_csv_path: Optional[Path] = None,
    ) -> None:
        try:
            self.data_ingestion_config = data_ingestion_config
            self.local_csv_path = local_csv_path or DEFAULT_LOCAL_CSV
        except Exception as exc:
            raise NetworkSecurityException(exc, sys) from exc

    def export_collection_as_dataframe(self) -> pd.DataFrame:
        """Read dataset from MongoDB if MONGO_DB_URL is set, else fall back to local CSV."""
        try:
            mongo_url = os.getenv("MONGO_DB_URL", "").strip()
            if mongo_url:
                import pymongo

                client = pymongo.MongoClient(mongo_url)
                collection = client[self.data_ingestion_config.database_name][
                    self.data_ingestion_config.collection_name
                ]
                df = pd.DataFrame(list(collection.find()))
                if "_id" in df.columns:
                    df = df.drop(columns=["_id"])
            else:
                if not self.local_csv_path.exists():
                    raise FileNotFoundError(
                        f"MONGO_DB_URL is unset and local CSV not found at '{self.local_csv_path}'."
                    )
                logging.info("Reading phishing dataset from local CSV: %s", self.local_csv_path)
                df = pd.read_csv(self.local_csv_path)

            df.replace({"na": np.nan}, inplace=True)
            return df
        except Exception as exc:
            raise NetworkSecurityException(exc, sys) from exc

    def export_data_into_feature_store(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        try:
            feature_store_file_path = self.data_ingestion_config.feature_store_file_path
            os.makedirs(os.path.dirname(feature_store_file_path), exist_ok=True)
            dataframe.to_csv(feature_store_file_path, index=False, header=True)
            return dataframe
        except Exception as exc:
            raise NetworkSecurityException(exc, sys) from exc

    def split_data_as_train_test(self, dataframe: pd.DataFrame) -> None:
        try:
            train_set, test_set = train_test_split(
                dataframe,
                test_size=self.data_ingestion_config.train_test_split_ratio,
                random_state=42,
            )
            os.makedirs(
                os.path.dirname(self.data_ingestion_config.training_file_path), exist_ok=True
            )
            train_set.to_csv(
                self.data_ingestion_config.training_file_path, index=False, header=True
            )
            test_set.to_csv(self.data_ingestion_config.testing_file_path, index=False, header=True)
            logging.info("Exported train (%d) and test (%d) splits.", len(train_set), len(test_set))
        except Exception as exc:
            raise NetworkSecurityException(exc, sys) from exc

    def initiate_data_ingestion(self) -> DataIngestionArtifact:
        try:
            dataframe = self.export_collection_as_dataframe()
            dataframe = self.export_data_into_feature_store(dataframe)
            self.split_data_as_train_test(dataframe)
            return DataIngestionArtifact(
                trained_file_path=self.data_ingestion_config.training_file_path,
                test_file_path=self.data_ingestion_config.testing_file_path,
            )
        except Exception as exc:
            raise NetworkSecurityException(exc, sys) from exc
