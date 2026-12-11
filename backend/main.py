
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from pathlib import Path
import pandas as pd
import joblib

app = FastAPI(title="Student Stress Detection API")

# Allow frontend to communicate with backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "stress_model.pkl"

model = joblib.load(MODEL_PATH)

# Questionnaire input
class StudentData(BaseModel):
    sleep_quality: int = Field(ge=1, le=5)
    headaches: int = Field(ge=1, le=5)
    academic_performance: int = Field(ge=1, le=5)
    study_load: int = Field(ge=1, le=5)
    extracurricular: int = Field(ge=1, le=5)


@app.get("/")
def home():
    return {"message": "Student Stress Detection API is running!"}


@app.post("/predict")
def predict(data: StudentData):

    input_data = pd.DataFrame([{
        "Kindly Rate your Sleep Quality 😴": data.sleep_quality,
        "How many times a week do you suffer headaches 🤕?": data.headaches,
        "How would you rate you academic performance 👩‍🎓?": data.academic_performance,
        "how would you rate your study load?": data.study_load,
        "How many times a week you practice extracurricular activities 🎾?": data.extracurricular
    }])

    prediction = model.predict(input_data)[0]

    return {
        "predicted_stress_level": int(prediction),
        "message": "Prediction generated successfully. This is an estimate, not a medical diagnosis."
    }
