import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')
# suppress the repeated xgboost warning about use_label_encoder
warnings.filterwarnings('ignore', message=r".*use_label_encoder.*")

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc,
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier

# 1. Load Data
df = pd.read_csv('cardio_train.csv', sep=';')

# 2. Feature Engineering
df = df.drop('id', axis=1)

# Add BMI
df['BMI'] = df['weight'] / ((df['height']/100) ** 2)

# Blood Pressure Features
df['ap_diff'] = df['ap_hi'] - df['ap_lo']
df['ap_hi_over_lo'] = df['ap_hi'] / (df['ap_lo'] + 1e-9)
df['is_hyper'] = ((df['ap_hi'] >= 140) & (df['ap_lo'] >= 90)).astype(int)

# Age in years
df['age_years'] = (df['age'] / 365).astype(int)
# safe creation of age_bucket (ensure numeric labels)
df['age_bucket'] = pd.cut(df['age_years'], bins=[0,30,40,50,60,100], labels=[0,1,2,3,4])
df['age_bucket'] = df['age_bucket'].astype(int)

# Cholesterol & glucose as categorical
df['cholesterol'] = df['cholesterol'].replace({1:0, 2:1, 3:2})
df['gluc'] = df['gluc'].replace({1:0, 2:1, 3:2})
df['gender'] = df['gender'].map({1:0, 2:1})

# Smoking/Alcohol/Active interactions
df['bad_habits'] = df[['smoke', 'alco']].sum(axis=1)
df['active_bin'] = df['active'].astype(int)
df['smoke_alco'] = (df['smoke'] & df['alco']).astype(int)

# Drop original 'age'
df = df.drop('age', axis=1)

# Prepare X and y
X = df.drop('cardio', axis=1)
y = df['cardio']

# 3. Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)

# 4. Pipelines and Hyperparameter Tuning
# Standardize continuous variables only
cont_features = ['height', 'weight', 'ap_hi', 'ap_lo', 'BMI', 'ap_diff', 'ap_hi_over_lo', 'age_years']

scaler = StandardScaler()
# Note: use .loc to avoid potential SettingWithCopy issues
X_train.loc[:, cont_features] = scaler.fit_transform(X_train.loc[:, cont_features])
X_test.loc[:, cont_features] = scaler.transform(X_test.loc[:, cont_features])

# Random Forest Hyperparameter Tuning
rf_params = {
    'n_estimators': [100, 300],
    'max_depth': [6, 10, None],
    'min_samples_split': [2, 5, 10]
}
rf = RandomForestClassifier(random_state=42)
rf_grid = GridSearchCV(rf, rf_params, cv=3, scoring='roc_auc', n_jobs=-1)
rf_grid.fit(X_train, y_train)
best_rf = rf_grid.best_estimator_

# XGBoost Hyperparameter Tuning
xgb_params = {
    'n_estimators': [100, 300],
    'max_depth': [5, 8, 12],
    'learning_rate': [0.1, 0.2],
    'subsample': [0.8, 1],
    'eval_metric': ['logloss']
}
# remove deprecated use_label_encoder and silence xgboost logs with verbosity=0
xgb = XGBClassifier(random_state=42, verbosity=0)
xgb_grid = GridSearchCV(xgb, xgb_params, cv=3, scoring='roc_auc', n_jobs=-1)
xgb_grid.fit(X_train, y_train)
best_xgb = xgb_grid.best_estimator_

# 5. Evaluation Helper
def evaluate(model, X_test, y_test, model_name):
    y_pred = model.predict(X_test)

    # get decision scores for ROC AUC (predict_proba preferred, fallback to decision_function)
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        y_score = model.decision_function(X_test)
    else:
        # fallback to predictions (not ideal for ROC)
        y_score = y_pred

    acc = accuracy_score(y_test, y_pred)
    auc_score = roc_auc_score(y_test, y_score)

    print(f"\n----- {model_name} Evaluation -----")
    # print best params compactly if possible
    params = model.get_params() if hasattr(model, "get_params") else {}
    print(f"Best Parameters (sample): { {k: params[k] for k in list(params)[:10]} }")
    print(f"Accuracy: {acc:.4f}")
    print(f"ROC AUC Score: {auc_score:.4f}")
    print("Classification Report:\n", classification_report(y_test, y_pred))
    print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))

    # Confusion Matrix Plot
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=model.classes_ if hasattr(model, "classes_") else [0,1])
    fig_cm, ax_cm = plt.subplots(figsize=(6,4))
    disp.plot(ax=ax_cm, cmap='Blues', colorbar=False)
    ax_cm.set_title(f"Confusion Matrix - {model_name}")
    plt.tight_layout()
    plt.show()

    # ROC Curve Plot
    fpr, tpr, _ = roc_curve(y_test, y_score)
    roc_auc_value = auc(fpr, tpr)

    fig_roc, ax_roc = plt.subplots(figsize=(6,4))
    ax_roc.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc_value:.3f})", lw=2)
    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1)
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title(f"ROC–AUC Curve - {model_name}")
    ax_roc.legend(loc="lower right")
    ax_roc.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    return acc, auc_score

# 6. Evaluate Both Models
rf_acc, rf_auc = evaluate(best_rf, X_test, y_test, "Random Forest")
xgb_acc, xgb_auc = evaluate(best_xgb, X_test, y_test, "XGBoost")

if xgb_auc > rf_auc:
    print("\nOverall, XGBoost performed BEST (higher ROC AUC score).")
else:
    print("\nOverall, Random Forest performed BEST (higher ROC AUC score).")