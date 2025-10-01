import pandas as pd
import numpy as np

# Set seed for reproducibility
np.random.seed(42)

# Number of students
n_students = 1000

# Generate base quiz scores (2–5)
Q1 = np.random.randint(2, 6, size=n_students)
Q2 = np.random.randint(2, 6, size=n_students)
Q3 = np.random.randint(2, 6, size=n_students)
Q4 = np.random.randint(2, 6, size=n_students)
Q5 = np.random.randint(2, 6, size=n_students)

# Add random noise: +/- 1 for 20% of students to simulate real variation
for arr in [Q1, Q2, Q3, Q4, Q5]:
    noise_idx = np.random.choice(n_students, size=int(0.2*n_students), replace=False)
    arr[noise_idx] += np.random.choice([-1, 1], size=noise_idx.shape[0])
    arr = np.clip(arr, 2, 5)  # Keep scores within 2-5

# Generate extra features
Homework_Completion = np.random.randint(2, 6, size=n_students)
Class_Participation = np.random.randint(2, 6, size=n_students)

# Create DataFrame
df = pd.DataFrame({
    "Student_ID": [f"S{i+1}" for i in range(n_students)],
    "Q1": Q1,
    "Q2": Q2,
    "Q3": Q3,
    "Q4": Q4,
    "Q5": Q5,
    "Homework_Completion": Homework_Completion,
    "Class_Participation": Class_Participation
})

# Total Score = sum of all features
df["Total_Score"] = df[["Q1","Q2","Q3","Q4","Q5","Homework_Completion","Class_Participation"]].sum(axis=1)

# Pass/Fail threshold = 21 (adjusted for extra features)
df["Pass_Fail"] = df["Total_Score"].apply(lambda x: "Pass" if x >= 21 else "Fail")

# Save expanded dataset
output_path = "data/clean/student_quiz_expanded1000_realistic.csv"
df.to_csv(output_path, index=False)

print(f"Expanded realistic dataset saved with {n_students} rows at {output_path}")
print(df.head())
print(df["Pass_Fail"].value_counts())


