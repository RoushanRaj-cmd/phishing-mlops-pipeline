"""Utility to upload the local phishing CSV dataset into MongoDB Atlas."""

import json
import os
import sys

import certifi
import pandas as pd
import pymongo
from dotenv import load_dotenv

from networksecurity.exception.exception import NetworkSecurityException
from networksecurity.logging.logger import logging

load_dotenv()


class NetworkDataExtract:
    """Converts CSV datasets into JSON records and bulk-inserts them into MongoDB."""

    def csv_to_json_converter(self, file_path: str) -> list[dict]:
        try:
            data = pd.read_csv(file_path)
            data.reset_index(drop=True, inplace=True)
            return list(json.loads(data.T.to_json()).values())
        except Exception as exc:
            raise NetworkSecurityException(exc, sys) from exc

    def insert_data_mongodb(self, records: list[dict], database: str, collection: str) -> int:
        try:
            mongo_url = os.getenv("MONGO_DB_URL", "").strip()
            if not mongo_url:
                raise ValueError("MONGO_DB_URL environment variable is not set.")
            client = pymongo.MongoClient(mongo_url, tlsCAFile=certifi.where())
            col = client[database][collection]
            col.insert_many(records)
            logging.info("Inserted %d records into %s.%s", len(records), database, collection)
            return len(records)
        except Exception as exc:
            raise NetworkSecurityException(exc, sys) from exc


if __name__ == "__main__":
    FILE_PATH = "Network_Data/phisingData.csv"
    DATABASE = os.getenv("MONGO_DATABASE", "ROUSHANAI")
    COLLECTION = os.getenv("MONGO_COLLECTION", "NetworkData")
    extractor = NetworkDataExtract()
    records = extractor.csv_to_json_converter(file_path=FILE_PATH)
    inserted = extractor.insert_data_mongodb(records, DATABASE, COLLECTION)
    print(f"Uploaded {inserted} records to {DATABASE}.{COLLECTION}.")
