# Employee Attrition Analysis and Management

A machine learning and exploratory data analysis (EDA) notebook for predicting employee attrition and identifying key workforce factors using the IBM HR Employee Attrition dataset (`WA_Fn-UseC_-HR-Employee-Attrition.csv`).

## Overview

- **Dataset:** 1,470 employee records, 35 original features, 0 missing values.
- **Target Variable:** `Attrition` (`Yes` / `No`), with a class imbalance of roughly **16% attrition** (`Yes`) vs. **84%** (`No`).
- **Key Workflow:**
  1. Data inspection, missing-value checks, and summary statistics.
  2. Feature cleanup (dropping constant/identifier columns: `Over18`, `StandardHours`, `EmployeeCount`, `EmployeeNumber`).
  3. Visual EDA (box plots, scatter plots, histograms, and attrition count plots across categorical columns).
  4. Encoding (`OneHotEncoder` / `get_dummies` for nominal categories and `OrdinalEncoder` for `BusinessTravel`, `OverTime`, and `Attrition`).
  5. Correlation analysis and feature pruning (including dropping highly collinear features such as `YearsInCurrentRole` and `YearsWithCurrManager`).
  6. Class imbalance handling using **SMOTE** (`sampling_strategy=1`, `random_state=0`).
  7. Model training, hyperparameter tuning, feature selection (`RFE`, `SelectKBest`), ensembling (`VotingClassifier`, `StackingClassifier`), and a Keras neural network feature-selection experiment.

## Models & Reported Results

Note: Several experiments in the notebook evaluate on SMOTE-resampled splits while others evaluate on the original un-resampled split, so metrics are not directly comparable across every cell.

| Model / Experiment | Notes | Reported Accuracy |
| --- | --- | --- |
| Logistic Regression | `solver='liblinear'` | ~85.2% |
| SVC | Tuned / final run in notebook | ~67.4% |
| GaussianNB | `train_test_ml_model` | 71.1% |
| DecisionTreeClassifier | `train_test_ml_model` | 87.4% |
| ExtraTreeClassifier | `train_test_ml_model` | 81.6% |
| RandomForestClassifier | 1,000 trees, `max_depth=4` | ~90.1% |
| VotingClassifier | Hard voting (SVM, DT, RF) | ~90.7% |
| StackingClassifier | KNN, RF, SVC, DT + LogisticRegression meta | ~93.5% (peak run) |
| RFE / SelectKBest + Stacking | Original split experiments | ~84.7% – 86.4% |
| SVC (`poly` / `rbf`, `degree=8`) | Original split experiments | ~86.7% |

## Project Structure

- `EmployeeAttritionAndManagement.ipynb` — End-to-end EDA, preprocessing, feature selection, and modeling notebook.
- `WA_Fn-UseC_-HR-Employee-Attrition.csv` — Source HR attrition dataset (referenced locally in the notebook; update the path before running).

## Setup & Usage

1. Install dependencies:
   ```bash
   pip install numpy pandas scipy scikit-learn imbalanced-learn matplotlib seaborn plotly xgboost lightgbm catboost tensorflow
