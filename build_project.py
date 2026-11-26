import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve, classification_report
)

# Output directories
BASE_DIR = r"C:\Users\HP\.gemini\antigravity\scratch\real_world_data_project"
DATA_DIR = os.path.join(BASE_DIR, "data")
FIG_DIR = os.path.join(BASE_DIR, "figures")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 1. Generate Realistic Patient Clinical Dataset
np.random.seed(42)
n_samples = 1500

age = np.random.normal(54, 11, n_samples).clip(28, 82).astype(int)
sex = np.random.binomial(1, 0.65, n_samples) # 1 = Male, 0 = Female
cp = np.random.choice([0, 1, 2, 3], size=n_samples, p=[0.48, 0.17, 0.28, 0.07]) # Chest pain type
trestbps = np.random.normal(132, 18, n_samples).clip(90, 200).astype(int) # Resting blood pressure
chol = np.random.normal(246, 52, n_samples).clip(120, 560).astype(int) # Serum cholesterol mg/dl
fbs = np.random.binomial(1, 0.15, n_samples) # Fasting blood sugar > 120 mg/dl
restecg = np.random.choice([0, 1, 2], size=n_samples, p=[0.5, 0.48, 0.02])
thalach = (208 - 0.7 * age + np.random.normal(0, 16, n_samples)).clip(70, 205).astype(int) # Max heart rate
exang = np.random.binomial(1, 0.32, n_samples) # Exercise induced angina
oldpeak = (np.random.exponential(0.8, n_samples) * (exang * 1.4 + 0.6)).clip(0, 6.2).round(1) # ST depression
slope = np.random.choice([0, 1, 2], size=n_samples, p=[0.08, 0.46, 0.46])
ca = np.random.choice([0, 1, 2, 3], size=n_samples, p=[0.58, 0.22, 0.13, 0.07]) # Major vessels
thal = np.random.choice([1, 2, 3], size=n_samples, p=[0.06, 0.55, 0.39]) # Thalassemia type

# Clinical risk score formula to establish realistic ground truth with stochastic noise
logit = (
    -3.8
    + 0.035 * (age - 50)
    + 0.55 * sex
    + 0.70 * cp
    + 0.015 * (trestbps - 130)
    + 0.008 * (chol - 240)
    + 0.35 * fbs
    - 0.028 * (thalach - 150)
    + 0.85 * exang
    + 0.60 * oldpeak
    + 0.45 * ca
    + 0.40 * (thal == 2).astype(int)
    + np.random.normal(0, 0.5, n_samples)
)
prob = 1 / (1 + np.exp(-logit))
target = (prob >= 0.5).astype(int)

df = pd.DataFrame({
    'patient_id': [f"PAT-{10000+i}" for i in range(n_samples)],
    'age': age,
    'sex': sex,
    'chest_pain_type': cp,
    'resting_bp': trestbps,
    'cholesterol': chol,
    'fasting_blood_sugar': fbs,
    'rest_ecg': restecg,
    'max_heart_rate': thalach,
    'exercise_angina': exang,
    'st_depression': oldpeak,
    'st_slope': slope,
    'major_vessels': ca,
    'thalassemia': thal,
    'heart_disease_risk': target
})

data_path = os.path.join(DATA_DIR, "patient_clinical_records.csv")
df.to_csv(data_path, index=False)
print(f"Dataset created with shape {df.shape} at {data_path}")

# 2. Exploratory Data Analysis & Statistics
eda_summary = {
    'total_patients': len(df),
    'positive_cases': int(df['heart_disease_risk'].sum()),
    'prevalence_rate': float((df['heart_disease_risk'].mean() * 100).round(2)),
    'mean_age': float(df['age'].mean().round(2)),
    'mean_cholesterol': float(df['cholesterol'].mean().round(2)),
    'mean_resting_bp': float(df['resting_bp'].mean().round(2)),
    'male_ratio': float((df['sex'].mean() * 100).round(2)),
    'missing_values': int(df.isnull().sum().sum())
}

with open(os.path.join(OUTPUT_DIR, "eda_summary.json"), 'w') as f:
    json.dump(eda_summary, f, indent=4)

# 3. Visualizations
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

# Figure 1: Demographic & Clinical Distributions
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

sns.histplot(data=df, x='age', hue='heart_disease_risk', kde=True, ax=axes[0, 0], palette=['#2b5c8f', '#d9534f'], bins=20)
axes[0, 0].set_title("Age Distribution by Heart Disease Status", fontsize=12, fontweight='bold')
axes[0, 0].set_xlabel("Age (years)")

sns.boxplot(data=df, x='heart_disease_risk', y='cholesterol', ax=axes[0, 1], palette=['#4575b4', '#d73027'])
axes[0, 1].set_title("Serum Cholesterol Levels by Disease Status", fontsize=12, fontweight='bold')
axes[0, 1].set_xticklabels(['Low Risk / Healthy', 'High Risk / Heart Disease'])

sns.boxplot(data=df, x='heart_disease_risk', y='max_heart_rate', ax=axes[1, 0], palette=['#74add1', '#f46d43'])
axes[1, 0].set_title("Max Heart Rate Achieved vs Heart Disease", fontsize=12, fontweight='bold')
axes[1, 0].set_xticklabels(['Low Risk / Healthy', 'High Risk / Heart Disease'])

sns.countplot(data=df, x='chest_pain_type', hue='heart_disease_risk', ax=axes[1, 1], palette=['#313695', '#a50026'])
axes[1, 1].set_title("Chest Pain Type Breakdown by Risk", fontsize=12, fontweight='bold')
axes[1, 1].set_xlabel("Chest Pain Category (0: Typical, 1: Atypical, 2: Non-anginal, 3: Asymptomatic)")

plt.tight_layout()
fig1_path = os.path.join(FIG_DIR, "01_demographic_and_clinical_distribution.png")
plt.savefig(fig1_path, dpi=300)
plt.close()

# Figure 2: Correlation Heatmap
plt.figure(figsize=(11, 8))
numeric_cols = [c for c in df.columns if c != 'patient_id']
corr = df[numeric_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm', vmin=-0.7, vmax=0.7, linewidths=0.5)
plt.title("Clinical Feature Correlation Matrix", fontsize=14, fontweight='bold', pad=15)
plt.tight_layout()
fig2_path = os.path.join(FIG_DIR, "02_correlation_matrix.png")
plt.savefig(fig2_path, dpi=300)
plt.close()

# 4. Machine Learning Modeling & Preprocessing
features = [
    'age', 'sex', 'chest_pain_type', 'resting_bp', 'cholesterol',
    'fasting_blood_sugar', 'rest_ecg', 'max_heart_rate', 'exercise_angina',
    'st_depression', 'st_slope', 'major_vessels', 'thalassemia'
]
X = df[features]
y = df['heart_disease_risk']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Random Forest': RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=120, learning_rate=0.08, max_depth=4, random_state=42)
}

results = {}
preds = {}
probs = {}

for name, model in models.items():
    if name == 'Logistic Regression':
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(X_test_scaled)[:, 1]
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='roc_auc')
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='roc_auc')
        
    preds[name] = y_pred
    probs[name] = y_prob
    
    results[name] = {
        'Accuracy': float(accuracy_score(y_test, y_pred)),
        'Precision': float(precision_score(y_test, y_pred)),
        'Recall': float(recall_score(y_test, y_pred)),
        'F1_Score': float(f1_score(y_test, y_pred)),
        'ROC_AUC': float(roc_auc_score(y_test, y_prob)),
        'CV_ROC_AUC_Mean': float(cv_scores.mean()),
        'CV_ROC_AUC_Std': float(cv_scores.std())
    }

results_df = pd.DataFrame(results).T
results_df.to_csv(os.path.join(OUTPUT_DIR, "model_comparison_metrics.csv"))
print("Model Evaluation Results:")
print(results_df)

# Figure 3: Model Performance Comparison Bar Chart
fig, ax = plt.subplots(figsize=(10, 6))
metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1_Score', 'ROC_AUC']
plot_df = results_df[metrics_to_plot].reset_index().melt(id_vars='index', var_name='Metric', value_name='Score')
sns.barplot(data=plot_df, x='Metric', y='Score', hue='index', palette='Blues_r', ax=ax)
ax.set_ylim(0.7, 1.0)
ax.set_title("Machine Learning Model Performance Benchmarking", fontsize=14, fontweight='bold')
ax.set_ylabel("Score (0.7 - 1.0)")
ax.set_xlabel("Evaluation Metric")
ax.legend(title="Algorithm", loc='lower right')
plt.tight_layout()
fig3_path = os.path.join(FIG_DIR, "03_model_performance_comparison.png")
plt.savefig(fig3_path, dpi=300)
plt.close()

# Figure 4: ROC Curves & Confusion Matrix (Best Model)
best_model_name = results_df['ROC_AUC'].idxmax()
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for name in models.keys():
    fpr, tpr, _ = roc_curve(y_test, probs[name])
    axes[0].plot(fpr, tpr, label=f"{name} (AUC = {results[name]['ROC_AUC']:.3f})", linewidth=2)

axes[0].plot([0, 1], [0, 1], 'k--', alpha=0.6)
axes[0].set_title("Receiver Operating Characteristic (ROC) Curves", fontsize=12, fontweight='bold')
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].legend(loc='lower right')

cm = confusion_matrix(y_test, preds[best_model_name])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1], cbar=False,
            xticklabels=['Predicted Healthy', 'Predicted Disease'],
            yticklabels=['Actual Healthy', 'Actual Disease'])
axes[1].set_title(f"Confusion Matrix: {best_model_name}", fontsize=12, fontweight='bold')
axes[1].set_ylabel("Actual Label")
axes[1].set_xlabel("Predicted Label")

plt.tight_layout()
fig4_path = os.path.join(FIG_DIR, "04_roc_curves_and_confusion_matrix.png")
plt.savefig(fig4_path, dpi=300)
plt.close()

# Figure 5: Feature Importance from Best Ensemble Model
best_rf = models['Random Forest']
importances = best_rf.feature_importances_
feat_imp = pd.Series(importances, index=features).sort_values(ascending=True)

plt.figure(figsize=(10, 6))
feat_imp.plot(kind='barh', color='#2b5c8f')
plt.title("Feature Importance Ranking (Random Forest Classifier)", fontsize=13, fontweight='bold')
plt.xlabel("Gini Importance Score")
plt.ylabel("Clinical Feature")
plt.tight_layout()
fig5_path = os.path.join(FIG_DIR, "05_feature_importance.png")
plt.savefig(fig5_path, dpi=300)
plt.close()

print("Execution complete. All artifacts generated successfully.")
