# app.py
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from datetime import datetime, timezone

from main_files.pipeline.prediction_pipeline import PredictPipeline
from main_files.etl.mongo_client import MongoDBClient

# --- Initialize ---
app = FastAPI(title="Crop & Fertilizer Advisory API")

# --- Add CORS Middleware ---
origins = [
    "http://localhost:3000",  # Allow your Next.js frontend
    "http://localhost:3001",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


pipeline = PredictPipeline()
mongo_client = MongoDBClient()

# --- Collections for farmer inputs ---
crop_input_col = mongo_client.get_crop_collection()        # Stores crop inputs from farmers
fert_input_col = mongo_client.get_fertilizer_collection()  # Stores fertilizer inputs from farmers

# --- Request Schemas ---
class CropRequest(BaseModel):
    N: int
    P: int
    K: int
    temperature: float
    humidity: float
    ph: float
    rainfall: float

class FertilizerRequest(BaseModel):
    Temperature: float
    Humidity: float
    Moisture: float
    Soil_Type: str
    Crop_Type: str
    Nitrogen: int
    Phosphorous: int
    Potassium: int

# --- Routes ---
@app.get("/")
def root():
    return {"message": "Crop & Fertilizer Prediction API is running 🚀"}

@app.post("/predict/crop")
def predict_crop(req: CropRequest):
    try:
        features = [
            req.N, req.P, req.K,
            req.temperature, req.humidity,
            req.ph, req.rainfall
        ]
        # Raw prediction (e.g., "Rice")
        raw_result = pipeline.predict_crop(features)
        # Label encoded (e.g., 20)
        encoded_result = int(pipeline.crop_encoder.transform([raw_result])[0])

        # Log farmer input + prediction in the same collection
        crop_input_col.insert_one({
            "input": req.dict(),
            "prediction": encoded_result,
            "raw_prediction": raw_result,
            "timestamp": datetime.now(timezone.utc)
        })

        return {"recommended_crop": raw_result}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error in crop prediction: {e}")


@app.post("/predict/fertilizer")
def predict_fertilizer(req: FertilizerRequest):
    try:
        input_dict = req.dict()
        # Raw prediction (e.g., "Urea")
        raw_result = pipeline.predict_fertilizer(input_dict)
        # Label encoded (e.g., 6)
        encoded_result = int(pipeline.fert_encoder.transform([raw_result])[0])

        # Log farmer input + prediction in the same collection
        fert_input_col.insert_one({
            "input": input_dict,
            "prediction": encoded_result,
            "raw_prediction": raw_result,
            "timestamp": datetime.now(timezone.utc)
        })

        return {"recommended_fertilizer": raw_result}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error in fertilizer prediction: {e}")

# --- Run ---
if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
