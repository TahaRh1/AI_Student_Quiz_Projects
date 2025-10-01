# compare_models.py
import pandas as pd

# Accuracies from each model (replace with your actual results if needed)
models = ['Baseline', 'Random Forest', 'XGBoost', 'Neural Network']
accuracies = [0.93, 0.93, 0.925, 0.97]  # current results from your runs

# Create a DataFrame
df = pd.DataFrame({'Model': models, 'Accuracy': accuracies})

# Save to CSV and TXT
df.to_csv('analysis/model_comparison.csv', index=False)
with open('analysis/model_comparison.txt', 'w') as f:
    f.write(df.to_string(index=False))

print("Model comparison saved to analysis/model_comparison.csv and .txt")
print(df)
