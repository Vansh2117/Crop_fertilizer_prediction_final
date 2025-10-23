# retrain_app.py
import os
import pandas as pd
from datetime import datetime
from main_files.etl.mongo_client import MongoDBClient
from main_files.constants.train_pipeline import (
    DATA_INGESTION_CROP_COLLECTION_NAME,
    DATA_INGESTION_FERT_COLLECTION_NAME,
    CROP_FILE_NAME,
    FERTILIZER_FILE_NAME
)
from main_files.entity.artifact_entity import DataTransformationArtifact
from main_files.entity.config_entity import ModelTrainerConfig
from main_files.components.data_transformation import DataTransformation
from main_files.components.model_trainer import ModelTrainer

def fetch_farmer_data():
    client = MongoDBClient()
    
    # Crop inputs
    crop_docs = list(client.database[DATA_INGESTION_CROP_COLLECTION_NAME].find({}, {"_id": 0}))
    crop_df = pd.DataFrame([doc["input"] for doc in crop_docs]) if crop_docs else pd.DataFrame()
    
    # Fertilizer inputs
    fert_docs = list(client.database[DATA_INGESTION_FERT_COLLECTION_NAME].find({}, {"_id": 0}))
    fert_df = pd.DataFrame([doc["input"] for doc in fert_docs]) if fert_docs else pd.DataFrame()

    return crop_df, fert_df

def retrain_models():
    print("Fetching farmer data from MongoDB...")
    crop_new, fert_new = fetch_farmer_data()

    # --- Crop retraining ---
    if not crop_new.empty:
        print(f"Appending {len(crop_new)} new crop samples...")
        crop_orig = pd.read_csv(os.path.join("data", CROP_FILE_NAME))
        crop_data = pd.concat([crop_orig, crop_new], ignore_index=True)
        crop_data.to_csv(os.path.join("data", CROP_FILE_NAME), index=False)

        # Transform data
        data_transformer = DataTransformation()
        crop_artifact = data_transformer.initiate_data_transformation("crop")

        # Train model
        trainer_config = ModelTrainerConfig()
        trainer = ModelTrainer(trainer_config, crop_artifact)
        trainer.train_task("crop")
        print("Crop model retrained and saved to 'models/crop_model.pkl'")

    # --- Fertilizer retraining ---
    if not fert_new.empty:
        print(f"Appending {len(fert_new)} new fertilizer samples...")
        fert_orig = pd.read_csv(os.path.join("data", FERTILIZER_FILE_NAME))
        fert_data = pd.concat([fert_orig, fert_new], ignore_index=True)
        fert_data.to_csv(os.path.join("data", FERTILIZER_FILE_NAME), index=False)

        # Transform data
        data_transformer = DataTransformation()
        fert_artifact = data_transformer.initiate_data_transformation("fertilizer")

        # Train model
        trainer_config = ModelTrainerConfig()
        trainer = ModelTrainer(trainer_config, fert_artifact)
        trainer.train_task("fertilizer")
        print("Fertilizer model retrained and saved to 'models/fertilizer_model.pkl'")

    print("Retraining completed successfully!")

if __name__ == "__main__":
    retrain_models()
