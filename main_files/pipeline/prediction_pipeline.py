# import os
# import sys
# import numpy as np
# import pandas as pd
# from main_files.utils.main_utils.utils import load_object
# from main_files.exception.exception import CropFertilizerException

# class PredictPipeline:
#     def __init__(self):
#         try:
#             # Load models and encoders
#             # Ensure these paths are correct for your latest trained artifacts
#             model_dir = "artifacts/09_13_2025_01_02_34/model_trainer/trained_model"
#             self.model_crop = load_object(os.path.join(model_dir, "crop_model.pkl"))
#             self.model_fert = load_object(os.path.join(model_dir, "fertilizer_model.pkl"))
            
#             # Ensure you have saved these encoders during training
#             self.crop_encoder = load_object("final_model/crop_label_encoder.pkl")
#             self.fert_encoder = load_object("final_model/fertilizer_label_encoder.pkl")
#         except Exception as e:
#             raise CropFertilizerException(e, sys)

#     def predict_crop(self, features: list):
#         """
#         Predict recommended crop.
#         Args:
#             features: list = [N, P, K, temperature, humidity, ph, rainfall]
#         """
#         try:
#             feature_names = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
#             df = pd.DataFrame([features], columns=feature_names)
            
#             # Assuming your model wrapper takes the dataframe and returns a numeric prediction
#             prediction = self.model_crop.predict(df)
#             prediction_int = np.round(prediction).astype(int)
            
#             predicted_crop = self.crop_encoder.inverse_transform(prediction_int)
#             return predicted_crop[0]  # return single prediction string
#         except Exception as e:
#             raise CropFertilizerException(e, sys)

#     def predict_fertilizer(self, features_dict: dict):
#         """
#         Predict recommended fertilizer.
#         Args:
#             features_dict: dict from FertilizerRequest
#         """
#         try:
#             # The order of columns must match the order the model was trained on.
#             feature_names = [
#                 "Temperature", "Humidity", "Moisture", "Soil_Type",
#                 "Crop_Type", "Nitrogen", "Phosphorous", "Potassium"
#             ]
            
#             df = pd.DataFrame([features_dict], columns=feature_names)
            
#             # Assuming your model wrapper takes the dataframe and returns a numeric prediction
#             prediction = self.model_fert.predict(df)
#             prediction_int = np.round(prediction).astype(int)

#             predicted_fertilizer = self.fert_encoder.inverse_transform(prediction_int)
#             return predicted_fertilizer[0] # return single prediction string
#         except Exception as e:
#             raise CropFertilizerException(e, sys)

import os
import sys
import numpy as np
import pandas as pd
from main_files.utils.main_utils.utils import load_object
from main_files.exception.exception import CropFertilizerException

class PredictPipeline:
    """
    Scalable prediction pipeline for Crop & Fertilizer advisory.
    Loads models from `models/` folder.
    """

    def __init__(self):
        try:
            # --- Crop ---
            self.crop_model = load_object("models/crop_model.pkl")
            self.crop_encoder = load_object("final_model/crop_label_encoder.pkl")

            # --- Fertilizer ---
            self.fert_model = load_object("models/fertilizer_model.pkl")
            self.fert_encoder = load_object("final_model/fertilizer_label_encoder.pkl")

        except Exception as e:
            raise CropFertilizerException(e, sys)

    def predict_crop(self, features: list):
        """
        Predict recommended crop based on SHC extracted features.

        Args:
            features: list = [N, P, K, temperature, humidity, ph, rainfall]

        Returns:
            predicted_crop: str
        """
        try:
            feature_names = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
            df = pd.DataFrame([features], columns=feature_names)

            # AdvisoryModel: predict(task_name, dataframe)
            prediction = self.crop_model.predict("crop", df)

            predicted_crop = self.crop_encoder.inverse_transform([int(prediction[0])])
            return predicted_crop[0]

        except Exception as e:
            raise CropFertilizerException(e, sys)

    def predict_fertilizer(self, input_features: dict):
        """
        Predict recommended fertilizer based on SHC + intended crop.

        Args:
            input_features: dict with keys like:
            {
                "Temperature": 26, "Humidity": 52, "Moisture": 38,
                "Soil_Type": "Sandy", "Crop_Type": "Wheat",
                "Nitrogen": 10, "Phosphorous": 5, "Potassium": 8
            }

        Returns:
            predicted_fertilizer: str
        """
        try:
            feature_names = [
                "Temperature", "Humidity", "Moisture",
                "Soil_Type", "Crop_Type",
                "Nitrogen", "Potassium", "Phosphorous"
            ]
            df = pd.DataFrame([input_features], columns=feature_names)

            prediction = self.fert_model.predict("fertilizer", df)

            predicted_fertilizer = self.fert_encoder.inverse_transform([int(prediction[0])])
            return predicted_fertilizer[0]

        except Exception as e:
            raise CropFertilizerException(e, sys)


