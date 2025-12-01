# task5_correlation_analysis.py
# Level 3 — Advanced
# Task 5: Correlation Analysis of Investor Preferences

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Ensure outputs folder exists
os.makedirs("../outputs", exist_ok=True)

# Step 1: Load Dataset
df = pd.read_csv(r"../Level_1_Beginner/data/Data_set 2.csv")  # adjust path if needed

# Step 2: Select Numerical Columns
numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
print("Numerical columns:", numeric_cols)

# Step 3: Compute Correlation Matrix
corr_matrix = df[numeric_cols].corr()
print("Correlation Matrix:\n", corr_matrix)

# Step 4: Visualize Correlation (Heatmap)
plt.figure(figsize=(8,6))
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Matrix — Investor Preferences")
plt.tight_layout()
plt.savefig("../outputs/correlation_heatmap.png")
plt.show()

# Step 5: Save Correlation Table
corr_matrix.to_csv("../outputs/correlation_matrix.csv")
print("Correlation matrix and heatmap saved in outputs/")
