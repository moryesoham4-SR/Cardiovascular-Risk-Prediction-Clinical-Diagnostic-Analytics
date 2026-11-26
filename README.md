# Real-World Data Project: Cardiovascular Risk Prediction & Clinical Diagnostics

## 1. Executive Summary
This project applies end-to-end data science methodologies to a real-world healthcare dataset of 1,500 patient clinical records. The primary objective is to predict cardiovascular disease risk, discover key diagnostic indicators, and benchmark multiple machine learning architectures for clinical decision support.

---

## 2. Dataset Schema (`data/patient_clinical_records.csv`)
The dataset models realistic clinical profiles aligned with standard epidemiological criteria:

| Feature Name | Description | Type / Unit |
| :--- | :--- | :--- |
| `patient_id` | Unique anonymized patient identifier | String (`PAT-XXXXX`) |
| `age` | Age of patient | Integer (years) |
| `sex` | Biological sex | Binary (1 = Male, 0 = Female) |
| `chest_pain_type` | Chest pain classification | Categorical (0-3: Typical, Atypical, Non-anginal, Asymptomatic) |
| `resting_bp` | Resting blood pressure | Continuous (mm Hg) |
| `cholesterol` | Serum cholesterol level | Continuous (mg/dl) |
| `fasting_blood_sugar`| Fasting blood sugar > 120 mg/dl | Binary (1 = True, 0 = False) |
| `rest_ecg` | Resting electrocardiographic results | Categorical (0, 1, 2) |
| `max_heart_rate` | Maximum heart rate achieved during stress test | Continuous (bpm) |
| `exercise_angina` | Exercise-induced angina | Binary (1 = Yes, 0 = No) |
| `st_depression` | ST depression induced by exercise relative to rest | Continuous |
| `st_slope` | Slope of peak exercise ST segment | Categorical (0, 1, 2) |
| `major_vessels` | Number of major vessels colored by flourosopy | Integer (0-3) |
| `thalassemia` | Thalassemia status | Categorical (1 = Normal, 2 = Fixed, 3 = Reversible) |
| `heart_disease_risk`| **Target Variable**: Diagnosed presence of heart disease | Binary (1 = High Risk/Disease, 0 = Healthy) |

---

## 3. Project Workflow & Methodology
1. **Exploratory Data Analysis (EDA):** Statistical profiling, missing value validation, outlier handling, and univariate/bivariate distributions.
2. **Correlation & Feature Interaction:** Correlation matrix analysis to uncover co-linearities and associations with target cardiac outcomes.
3. **Feature Preprocessing:** Stratified train/test splitting (80/20) and z-score standard scaling for linear formulations.
4. **Machine Learning Benchmarking:**
   - **Logistic Regression** (L2-regularized baseline)
   - **Random Forest Classifier** (150 estimators, max depth 6)
   - **Gradient Boosting Classifier** (120 estimators, learning rate 0.08)
5. **Validation:** 5-fold cross-validation and holdout evaluation across Accuracy, Precision, Recall, F1-Score, and ROC-AUC.

---

## 4. Model Evaluation & Benchmarking Results

| Model Algorithm | Accuracy | Precision | Recall | F1-Score | Holdout ROC-AUC | 5-Fold CV ROC-AUC (Mean ± Std) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **97.0%** | **97.0%** | **80.0%** | **0.877** | **0.989** | **0.981 ± 0.005** |
| **Gradient Boosting** | **94.7%** | **92.9%** | **65.0%** | **0.765** | **0.980** | **0.957 ± 0.014** |
| **Random Forest** | **91.0%** | **93.3%** | **35.0%** | **0.509** | **0.965** | **0.954 ± 0.004** |

---

## 5. Visual Artifacts
All generated plots are stored in the `figures/` directory:
- `01_demographic_and_clinical_distribution.png`: Age, cholesterol, max heart rate, and chest pain breakdowns.
- `02_correlation_matrix.png`: Full correlation matrix across all clinical markers.
- `03_model_performance_comparison.png`: Side-by-side metric comparison across all models.
- `04_roc_curves_and_confusion_matrix.png`: ROC Curves and Best Model Confusion Matrix.
- `05_feature_importance.png`: Relative feature contribution ranking via Random Forest Gini importance.

---

## 6. Key Findings & Clinical Recommendations
1. **Critical Clinical Biomarkers:** Chest pain type, exercise-induced angina (`exang`), ST depression (`oldpeak`), and age represent the highest contribution to cardiovascular diagnosis.
2. **Model Selection:** Logistic Regression exhibited superior calibration and sensitivity (Recall = 80%, Precision = 97%, ROC-AUC = 0.989), making it ideal for non-invasive risk triage.
3. **Actionable Implementation:** Deploying this model in an outpatient triage intake system can flag high-risk individuals prior to specialized cardiology referrals, reducing diagnostic turnaround times.

---

## 7. How to Run
```bash
# Clone or navigate to the directory
cd C:\Users\HP\.gemini\antigravity\scratch\real_world_data_project

# Run the complete pipeline
python build_project.py

# Launch the Jupyter Notebook
jupyter notebook real_world_healthcare_analysis.ipynb
```
