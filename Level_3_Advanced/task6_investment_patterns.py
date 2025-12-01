# task6_investment_patterns.py
# Level 3 — Advanced
# Task 6: Investment Patterns / Pivot Analysis

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Ensure outputs folder exists
os.makedirs("../outputs", exist_ok=True)

# Step 1: Load Dataset
df = pd.read_csv(r"../Level_1_Beginner/data/Data_set 2.csv")  # adjust path if needed

# Step 2: Create Pivot Table by Age
investment_cols = ['Mutual_Funds', 'Equity_Market', 'Debentures',
                   'Government_Bonds','Fixed_Deposits','PPF','Gold']

pivot_age = df.pivot_table(index='age', values=investment_cols, aggfunc='mean')
print("Pivot Table by Age:\n", pivot_age)

# Step 3: Visualize Pivot Table by Age
plt.figure(figsize=(10,6))
sns.heatmap(pivot_age, annot=True, cmap="YlGnBu", fmt=".2f")
plt.title("Investment Preferences by Age")
plt.tight_layout()
plt.savefig("../outputs/pivot_investment_by_age.png")
plt.show()

# Step 4: Optional - Pivot by Gender
# Standardize Gender column (optional)
df['gender'] = df['gender'].astype(str).str.title()

pivot_gender = df.pivot_table(index='gender', values=investment_cols, aggfunc='mean')
print("Pivot Table by Gender:\n", pivot_gender)

plt.figure(figsize=(8,6))
sns.heatmap(pivot_gender, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Investment Preferences by Gender")
plt.tight_layout()
plt.savefig("../outputs/pivot_investment_by_gender.png")
plt.show()

# Step 5: Save Pivot Tables (optional)
pivot_age.to_csv("../outputs/pivot_age.csv")
pivot_gender.to_csv("../outputs/pivot_gender.csv")

print("Pivot tables and heatmaps saved in outputs/")
