# Heart Disease Prediction using Machine Learning

Final year project at RNSIT to predict cardiovascular disease risk from patient health data.

## Problem
Early detection of heart disease is difficult as symptoms appear late. This system predicts risk using clinical parameters like blood pressure, cholesterol, glucose, BMI and lifestyle habits.

## Dataset
Cardiovascular Disease Dataset - 70,000 records
Features: Age, Gender, Height, Weight, Blood Pressure, Cholesterol, Glucose, Smoking, Alcohol, Physical Activity

## Approach
- Data cleaning and outlier removal
- Feature engineering: BMI, Pulse Pressure, Hypertension flag, Age in years
- Models compared: Random Forest, XGBoost
- Hyperparameter tuning using GridSearchCV
- Best model saved using Joblib for deployment

## Results
- Best Model: XGBoost
- Accuracy: ~76%
- ROC-AUC: 0.80

## Tech Stack
Python, Pandas, NumPy, Scikit-learn, XGBoost, Matplotlib, Seaborn, Joblib

## Files
- `main.ipynb` - EDA, training and evaluation
- `main.py / main2.py` - Prediction application
- `xgb_cardio_model.joblib` - Trained XGBoost model
- `cardio_scaler.joblib` - Scaler
- `cardio_features.joblib` - Feature list
