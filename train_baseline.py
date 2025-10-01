# train_baseline.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

# Load the realistic dataset
df = pd.read_csv("data/clean/student_quiz_expanded1000_realistic.csv")

# Define features and target
features = ["Q1", "Q2", "Q3", "Q4", "Q5", "Homework_Completion", "Class_Participation"]
X = df[features]
y = df["Pass_Fail"].map({"Fail": 0, "Pass": 1})  # convert to 0/1

# Split into train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Train a RandomForest classifier
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluation
acc = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)
print("Accuracy:", acc)
print("Classification Report:\n", report)

# Save results to file
with open("analysis/baseline_results.txt", "w") as f:
    f.write("Accuracy: " + str(acc) + "\n\n")
    f.write("Classification Report:\n" + report)


