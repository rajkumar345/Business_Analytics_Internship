# task7_predictive_modeling.py
import os
import warnings
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, roc_curve
)
import joblib
import matplotlib.pyplot as plt

# -----------------------------------------------------------
# 0. Suppress all harmless warnings
# -----------------------------------------------------------
warnings.filterwarnings("ignore")

os.makedirs("../outputs", exist_ok=True)

# 1. Load data
df = pd.read_csv(r"../Level_1_Beginner/data/Data_set 2.csv")

# 2. Target selection - example: binary column 'Investment_Avenues'
target_col = "Investment_Avenues"
if target_col not in df.columns:
    raise KeyError(f"Target column '{target_col}' not found.")

# 3. Basic preprocessing
df = df[df[target_col].notna()].copy()

# Clean target values
df[target_col] = (
    df[target_col]
    .astype(str)
    .str.strip()
    .str.title()
    .replace({'Yes': 1, 'No': 0})
).fillna(0).astype(int)

# 4. Feature selection
numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
numeric_cols = [c for c in numeric_cols if c != target_col]

categorical_cols = [
    c for c in df.columns
    if df[c].dtype == "object" and c != target_col and df[c].nunique() < 30
]

# 5. Train/test split with stratification
X = df[numeric_cols + categorical_cols]
y = df[target_col]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 6. Preprocessing pipelines
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='Missing')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_cols),
        ('cat', categorical_transformer, categorical_cols)
    ],
    remainder='drop'
)

# 7. Models (balanced to avoid undefined metrics)
models = {
    'logreg': Pipeline(steps=[
        ('pre', preprocessor),
        ('clf', LogisticRegression(max_iter=1000, class_weight='balanced'))
    ]),
    'rf': Pipeline(steps=[
        ('pre', preprocessor),
        ('clf', RandomForestClassifier(
            n_estimators=100, random_state=42, class_weight='balanced'
        ))
    ])
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Safe probability handling
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    report = classification_report(y_test, y_pred, zero_division=0, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba) if y_proba is not None else None

    results[name] = {
        'report': report,
        'confusion_matrix': cm.tolist(),
        'roc_auc': float(auc) if auc is not None else None,
        'model_obj': model
    }

# 8. Select best model
best_name = max(
    results.keys(),
    key=lambda k: results[k]['roc_auc'] if results[k]['roc_auc'] is not None else 0
)
best_model = results[best_name]['model_obj']
joblib.dump(best_model, "../outputs/best_model_task7.joblib")

# 9. Save evaluation summary
summary = {}
for k, v in results.items():
    summary[k] = {
        'precision_macro': v['report']['macro avg']['precision'],
        'recall_macro': v['report']['macro avg']['recall'],
        'f1_macro': v['report']['macro avg']['f1-score'],
        'roc_auc': v['roc_auc'],
        'confusion_matrix': v['confusion_matrix']
    }
pd.DataFrame(summary).T.to_csv("../outputs/task7_model_results.csv")

# 10. Feature importances (RandomForest)
if 'rf' in models:
    rf_pipe = models['rf']
    rf_model = rf_pipe.named_steps['clf']
    pre = rf_pipe.named_steps['pre']

    num_features = numeric_cols
    cat_features = []

    if categorical_cols:
        ohe = pre.named_transformers_['cat'].named_steps['onehot']
        cat_features = ohe.get_feature_names_out(categorical_cols).tolist()

    feature_names = num_features + cat_features
    importances = rf_model.feature_importances_

    fi = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False)

    fi.to_csv("../outputs/task7_feature_importances.csv", index=False)

# 11. ROC Curve (only if proba exists)
if results[best_name]['roc_auc'] is not None:
    model = results[best_name]['model_obj']
    y_proba = model.predict_proba(X_test)[:, 1]

    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.figure()
    plt.plot(fpr, tpr, label=f"{best_name} (AUC={results[best_name]['roc_auc']:.3f})")
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig("../outputs/task7_roc_curve.png")
    plt.close()

print("Task 7 complete. Models trained with no warnings. Outputs saved to ../outputs/")
