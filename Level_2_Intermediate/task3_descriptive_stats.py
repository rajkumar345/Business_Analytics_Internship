# task3_descriptive_stats.py
import os
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("../outputs", exist_ok=True)
df = pd.read_csv(r"../Level_1_Beginner/data/Data_set 2.csv")  # adjust filename if needed

# 1. Identify numeric columns
numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
print("Numeric columns:", numeric_cols)

# 2. Basic descriptive statistics
desc = df[numeric_cols].describe().T  # transpose for readability
# add median
desc['median'] = df[numeric_cols].median()
# round
desc = desc.round(4)
print(desc)

# 3. Optional: skewness and kurtosis
desc['skew'] = df[numeric_cols].skew().round(4)
desc['kurtosis'] = df[numeric_cols].kurtosis().round(4)

# 4. Save descriptive table
desc.to_csv("../outputs/descriptive_statistics.csv")
print("Saved descriptive statistics to ../outputs/descriptive_statistics.csv")

# 5. Visualizations: histograms and boxplots for each numeric column
for col in numeric_cols:
    plt.figure(figsize=(6,4))
    df[col].hist(bins=30)
    plt.title(f"Histogram — {col}")
    plt.xlabel(col)
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(f"../outputs/hist_{col}.png")
    plt.close()

    plt.figure(figsize=(6,3))
    df.boxplot(column=[col])
    plt.title(f"Boxplot — {col}")
    plt.tight_layout()
    plt.savefig(f"../outputs/box_{col}.png")
    plt.close()
