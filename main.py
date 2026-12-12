"""CLI runner executing the full phishing detection MLOps training pipeline."""

import argparse
import sys

from networksecurity.components.data_ingestion import DataIngestion
from networksecurity.components.data_transformation import DataTransformation
from networksecurity.components.data_validation import DataValidation
from networksecurity.components.model_trainer import ModelTrainer
from networksecurity.entity.config_entity import (
    DataIngestionConfig,
    DataTransformationConfig,
    DataValidationConfig,
    ModelTrainerConfig,
    TrainingPipelineConfig,
)
from networksecurity.exception.exception import NetworkSecurityException
from networksecurity.logging.logger import logging


def run_training_pipeline(enable_mlflow: bool = True, fast_mode: bool = False):
    """Run ingestion -> validation -> KNN transformation -> model training end-to-end."""
    try:
        pipeline_cfg = TrainingPipelineConfig()

        ingestion = DataIngestion(DataIngestionConfig(pipeline_cfg))
        ingestion_artifact = ingestion.initiate_data_ingestion()

        validation = DataValidation(ingestion_artifact, DataValidationConfig(pipeline_cfg))
        validation_artifact = validation.initiate_data_validation()

        transformation = DataTransformation(
            validation_artifact, DataTransformationConfig(pipeline_cfg)
        )
        transformation_artifact = transformation.initiate_data_transformation()

        trainer = ModelTrainer(
            ModelTrainerConfig(pipeline_cfg),
            transformation_artifact,
            enable_mlflow=enable_mlflow,
            fast_mode=fast_mode,
        )
        trainer_artifact = trainer.initiate_model_trainer()
        logging.info("Training pipeline completed: %s", trainer_artifact)
        return trainer_artifact
    except Exception as exc:
        raise NetworkSecurityException(exc, sys) from exc


def main() -> int:
    parser = argparse.ArgumentParser(description="Run phishing detection MLOps training pipeline.")
    parser.add_argument("--no-mlflow", action="store_true", help="Disable MLflow run logging.")
    parser.add_argument("--fast", action="store_true", help="Use reduced grid for fast smoke runs.")
    args = parser.parse_args()
    artifact = run_training_pipeline(enable_mlflow=not args.no_mlflow, fast_mode=args.fast)
    print(artifact)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
