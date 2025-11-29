from fastapi import FastAPI
import joblib
import pandas as pd
from pydantic import BaseModel

# Load the trained model pipeline
model = joblib.load('models/heart_disease_model.pkl')

app = FastAPI(title="Heart Disease Prediction API")

# Define Input Schema (Matches the columns in X)
class PatientData(BaseModel):
    age: int
    sex: int
    cp: int
    trestbps: int
    chol: int
    fbs: int
    restecg: int
    thalach: int
    exang: int
    oldpeak: float
    slope: int
    ca: int
    thal: int

@app.post("/predict")
def predict_heart_disease(data: PatientData):
    # Convert input to DataFrame
    df = pd.DataFrame([data.dict()])
    
    # Predict (Pipeline handles scaling/encoding automatically)
    prediction = model.predict(df)
    probability = model.predict_proba(df).max()
    
    result = "Heart Disease Detected" if prediction[0] == 1 else "Normal"
    
    return {
        "prediction": result,
        "probability": round(probability, 2)
    }