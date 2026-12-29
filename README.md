# Diabetes Prediction System | Machine Learning

## Overview
A machine learning project that predicts the likelihood of diabetes using patient health-related features. It uses a Random Forest Classifier with a preprocessing pipeline and a Flask backend for predictions.

## Technologies
- Python
- Pandas
- Scikit-learn
- Random Forest
- Flask
- Joblib

## Features
The model uses eight input features:
- Gender
- Age
- Hypertension
- Heart Disease
- Smoking History
- BMI
- HbA1c Level
- Blood Glucose Level

## Machine Learning Workflow
1. Data loading and cleaning
2. Feature selection
3. Stratified train-test splitting
4. Categorical feature encoding using OneHotEncoder
5. Random Forest model training
6. Model evaluation using Accuracy, ROC-AUC and Classification Report
7. Saving the trained pipeline using Joblib
8. Flask-based prediction API

## Model Configuration
| Parameter | Value |
|---|---|
| Algorithm | Random Forest Classifier |
| Estimators | 150 |
| Maximum Depth | 12 |
| Minimum Samples Split | 10 |
| Class Weight | Balanced |
| Random State | 42 |

## Project Structure
```text
Diabetes-Prediction/
├── app.py
├── model.py
├── data/
│   └── diabetes_prediction_dataset.csv
├── saved_models/
│   └── diabetes_rf_pipeline.pkl
├── templates/
│   └── index.html
├── static/
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Execution

1. Clone the repository.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Place the dataset inside the `data/` directory.

4. Train and save the model:

```bash
python model.py
```

5. Start the Flask application:

```bash
python app.py
```

6. Open the application:

`http://127.0.0.1:5000/`

## Evaluation
The model evaluates performance using:
- Accuracy
- ROC-AUC
- Precision
- Recall
- F1-Score

Actual evaluation results are generated when `model.py` is executed.

## Disclaimer
This project is developed for educational purposes. Predictions are not medical diagnoses and should not replace professional medical advice.

## Author
**Pranay Donge**

Aspiring Data Scientist | Python Developer | Machine Learning Enthusiast

GitHub: https://github.com/pranaydonge-afk
