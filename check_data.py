import pandas as pd

# 1. Load your raw dataset
data = pd.read_csv("data/raw/student_quiz_raw.csv")

# 2. Preview the data
print("Preview of data:")
print(data.head())

# 3. Dataset info
print("\nDataset Info:")
print(data.info())

# 4. Summary statistics
print("\nSummary Statistics:")
print(data.describe(include="all"))

# 5. Check for missing values
print("\nMissing Values per Column:")
print(data.isnull().sum())

# 6. Check for duplicates
print("\nNumber of duplicate rows:", data.duplicated().sum())

# 7. Add Total_Score column
data['Total_Score'] = data[['Q1','Q2','Q3','Q4','Q5']].sum(axis=1)

# 8. Save cleaned dataset
data.to_csv("data/clean/student_quiz_clean.csv", index=False)
print("\nUpdated dataset with Total_Score saved to data/clean/student_quiz_clean.csv")

# 9. Display updated dataset
print("\nUpdated dataset:")
print(data)


