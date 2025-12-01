# task4_preferred_investment.py
import os
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("../outputs", exist_ok=True)
df = pd.read_csv(r"../Level_1_Beginner/data/Data_set 2.csv")

# 1. Detect possible column names for investment avenue
candidates = [c for c in df.columns if 'invest' in c.lower() or 'avenue' in c.lower() or 'preference' in c.lower()]
if not candidates:
    raise KeyError("No likely investment column found. Check column names.")
investment_col = candidates[0]
print("Using column:", investment_col)

# 2. Clean column
s = df[investment_col].astype(str).str.strip().str.title().replace({'Nan':'Unknown','None':'Unknown'})
s = s.replace({'': 'Unknown', 'Na': 'Unknown', 'N/A': 'Unknown'})

# 3. Frequency and percentages
counts = s.value_counts(dropna=False)
percent = (s.value_counts(normalize=True) * 100).round(2)
summary = pd.DataFrame({'count': counts, 'proportion': percent})
print(summary)

# 4. Save summary
summary.to_csv("../outputs/investment_frequency.csv")

# 5. Visualize top categories (top 10)
top = counts.head(10)
plt.figure(figsize=(8,5))
top.plot(kind='barh')
plt.gca().invert_yaxis()  # largest on top
plt.xlabel("Count")
plt.title("Top Investment Avenues (by count)")
plt.tight_layout()
plt.savefig("../outputs/top_investment_avenues.png")
plt.close()

# 6. Print top result
top_category = counts.idxmax()
top_count = counts.max()
print(f"Most preferred investment avenue: {top_category} ({top_count} responses)")
