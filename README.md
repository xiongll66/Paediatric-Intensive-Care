# Identifying Key Factors of Mortality and Length of Stay in the Pediatric ICU Using Machine Learning

## Project Overview

This project applies machine learning methods to analyze **in-hospital mortality** and **length of stay (LOS)** in the Pediatric Intensive Care Unit (PICU). Using the Pediatric Intensive Care (PIC) Database from PhysioNet, we built interpretable models to identify key clinical factors associated with adverse outcomes.

### Objectives
- Predict prolonged ICU stay  
- Predict in-hospital mortality  
- Identify clinically meaningful risk factors using SHAP  

---

## Dataset

**Source:** PhysioNet  
**Database:** Pediatric Intensive Care (PIC) Database v1.1.0  

Dataset contains:
- 13,449 ICU admissions  
- ~13,000 pediatric patients  
- 17 relational tables (demographics, vitals, labs, diagnoses, procedures, outcomes)

---

## Feature Engineering

### Tables Merged
- PATIENTS  
- ADMISSIONS  
- ICUSTAYS  
- CHARTEVENTS  
- LABEVENTS  
- SURGERY_INFO  

### Processing Steps
- Aggregated high-frequency vitals and labs (mean, min, max, last)
- Coverage-based feature selection using elbow plots
- Diagnosis grouping into high-level categories
- Surgery indicators (`surgery_count`, `had_surgery`)
- Preserved missingness; median imputation inside modeling pipeline
- Removed identifiers and leakage-prone timestamps

---

## Problem Formulation

### 1. Length of Stay (LOS)

LOS models includes:

**Binary Classification**
- Short stay: < 3 days  
- Long stay: ≥ 3 days  

**Log-Transformed Regression**
- log(LOS + 1)
- Predictions exponentiated back to days  

---

### 2. Mortality Prediction

Binary classification using `HOSPITAL_EXPIRE_FLAG`.

Challenge:
- Severe class imbalance (~7% mortality)

Evaluation emphasized precision-recall metrics.

---

## Models Used

### Regression
- XGBoost Regressor  

### Classification
- XGBoost Classifier (tuned)

Hyperparameters optimized using randomized search with cross-validation.

---

## Model Interpretability

We used SHAP (SHapley Additive exPlanations) to interpret predictions.

### Key LOS Drivers
- Surgery count  
- Maximum heart rate  
- High bicarbonate (>28 mmol/L)  
- Low hemoglobin (<10 g/dL)  

### Key Mortality Drivers
- Low blood pH (acidosis)  
- Low platelet count  
- High lactate  
- Elevated pCO₂  
- Respiratory distress markers  

Models captured clinically plausible physiological signals.

---

## Technologies Used

- Python  
- pandas  
- scikit-learn  
- XGBoost  
- SHAP  
- NumPy  
- Matplotlib / Seaborn  

---

## Limitations

- Admission-level aggregation removes temporal trends  
- Mortality is rare, limiting precision  
- Coarse diagnosis grouping  
- Single-center dataset  

---

## Future Work

- Incorporate temporal modeling (time-series features)  
- Improve diagnosis encoding  
- External validation on additional pediatric ICU datasets  
- Explore causal inference methods  

---

## Authors

Group 6:
- Aarav Kalkar  
- Kevin Benny  
- Khushi Kantula  
- Ly Xiong  

---

## Citation

Goldberger et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals. *Circulation*.

Dataset available from PhysioNet (Pediatric Intensive Care Database v1.1.0).
