
<div align="center">

# 🧠 MindTrack

### AI-Powered Student Stress Estimation

An interactive machine learning web application that estimates student stress ratings using academic and lifestyle questionnaire responses.

<br>

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange)
![Backend](https://img.shields.io/badge/Backend-FastAPI-009688?logo=fastapi)
![Frontend](https://img.shields.io/badge/Frontend-HTML%20%7C%20CSS%20%7C%20JS-E34F26)
![Status](https://img.shields.io/badge/Status-Completed-success)

<br>

<a href="#screenshots">View Screenshots</a> •
<a href="#installation-and-setup">Installation</a> •
<a href="#machine-learning-models">ML Models</a>

</div>

---

> **Disclaimer:** This project is developed for educational purposes. Its predictions are experimental estimates, not medical diagnoses or professional mental health assessments.

## Features

- Student questionnaire with five input features.
- Machine learning-based stress rating prediction.
- Comparison of Logistic Regression, Decision Tree, and Random Forest.
- FastAPI backend for model predictions.
- Interactive frontend with progress tracking.
- Real-time communication between frontend and backend.
- Input validation and error handling.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Model Persistence | Joblib |
| Backend | FastAPI, Uvicorn |
| Frontend | HTML, CSS, JavaScript |
| Dataset | Student Stress Factors |

## Project Architecture

```text
MindTrack/
│
├── backend/
│   ├── inspect_data.py
│   ├── check_clean_data.py
│   ├── train.py
│   └── main.py
│
├── dataset/
│   ├── Student Stress Factors.csv
│   ├── Student Stress Factors (2).csv
│   └── stress_unique_records.csv
│
├── frontend/
│   └── index.html
│
├── models/
│   └── stress_model.pkl
│
└── README.md
```

## Dataset Information

The project uses the Student Stress Factors dataset.

The original CSV contained 520 rows and 6 columns. During data inspection, 416 exact duplicate rows were identified and removed, leaving 104 unique complete records.

### Input Features

1. Sleep Quality
2. Headache Frequency
3. Academic Performance
4. Study Load
5. Extracurricular Activity Frequency

### Target Variable

Stress Level — rated from 1 to 5.

### Data Preprocessing

- Inspected dataset structure and data types.
- Checked for missing values.
- Identified and removed exact duplicate records.
- Separated input features (X) and target (y).
- Used grouped train-test splitting to keep identical input combinations together.

**Dataset limitation:** Five input combinations have conflicting target labels. The dataset is small and contains repeated observations, so its suitability for reliable real-world predictions is limited.

## Machine Learning Models

Three classification algorithms were compared:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

### Model Evaluation Results

Three classification algorithms were compared using 5-fold group-aware cross-validation.

| Model | Mean Cross-Validation Accuracy |
|---|---:|
| Logistic Regression | 33.68% |
| Decision Tree | 32.50% |
| Random Forest | 40.88% |

Random Forest was selected based on its highest mean cross-validation accuracy.

**Final test accuracy: 33.33% (7 correct predictions out of 21 test records).**

Evaluation was performed using a grouped train-test split to prevent identical input combinations from appearing in both sets.

**Limitations:** The dataset contains only 104 unique records, and the test set contains just 21 records. Therefore, these results are preliminary and do not establish reliable real-world predictive performance.

## How the Application Works

1. A student enters five questionnaire responses.
2. The frontend sends the responses to the FastAPI backend.
3. The backend validates the inputs.
4. The trained Random Forest model generates a prediction.
5. The predicted stress rating is returned to the frontend.
6. The result is displayed on the website.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

```bash
cd stress-detection
```

### 2. Install Dependencies

```bash
pip install pandas numpy scikit-learn joblib fastapi uvicorn
```

### 3. Train the Model

```bash
python backend/train.py
```

This trains the classification models and saves the selected model in the `models` folder.

### 4. Start the Backend

```bash
python -m uvicorn backend.main:app --reload
```

The API will run at:

```text
http://127.0.0.1:8000
```

### 5. Open the Frontend

Open `frontend/index.html` in your browser while the backend is running.

### 6. Test the API

Visit:

```text
http://127.0.0.1:8000/docs
```

Use the interactive API documentation to test the `/predict` endpoint.

## Future Improvements

- Collect a larger, more reliable, independently labelled dataset.
- Investigate inconsistent labels and repeated observations.
- Improve model validation using group-aware cross-validation.
- Tune model hyperparameters.
- Improve model performance and reliability.
- Add visual analytics and prediction history.
- Deploy the application online.


## Application Screenshots

### 1. MindTrack Homepage

![MindTrack Homepage](screenshots/homepage.png)

### 2. Stress Prediction Result

![Stress Prediction Result](screenshots/prediction.png)

## Disclaimer

MindTrack is an educational machine learning project. It does not diagnose stress, anxiety, or any other medical or psychological condition. Predictions should not be used as a substitute for professional advice.

---

**Developed as an AI/ML portfolio project.**
