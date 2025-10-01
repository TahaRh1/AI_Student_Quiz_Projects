import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Ensure folders exist
if not os.path.exists("figures"):
    os.makedirs("figures")
if not os.path.exists("analysis"):
    os.makedirs("analysis")

# Load dataset
df = pd.read_csv("data/clean/student_quiz_expanded.csv")

# Create Pass/Fail column
df["Pass_Fail"] = df["Total_Score"].apply(lambda x: "Pass" if x >= 18 else "Fail")

# Save summary statistics
with open("analysis/eda_summary.txt", "w") as f:
    f.write("Pass/Fail counts:\n" + str(df["Pass_Fail"].value_counts()) + "\n\n")
    f.write("Quiz stats:\n" + str(df[["Q1","Q2","Q3","Q4","Q5","Total_Score"]].describe()) + "\n\n")
    f.write("Correlations:\n" + str(df[["Q1","Q2","Q3","Q4","Q5","Total_Score"]].corr()) + "\n")

# --- Plots ---

# Histogram of Total_Score
plt.hist(df["Total_Score"], bins=10, color='skyblue', edgecolor='black')
plt.title("Distribution of Total Scores")
plt.xlabel("Total Score")
plt.ylabel("Number of Students")
plt.savefig("figures/total_score_hist.png")
plt.close()

# Bar chart of Pass/Fail
df["Pass_Fail"].value_counts().plot(kind='bar', color=['green','red'])
plt.title("Pass/Fail Count")
plt.ylabel("Number of Students")
plt.savefig("figures/pass_fail_bar.png")
plt.close()

# Correlation heatmap
plt.figure(figsize=(8,6))
sns.heatmap(df[["Q1","Q2","Q3","Q4","Q5","Total_Score"]].corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("figures/correlation_heatmap.png")
plt.close()

# Average score per question for Pass vs Fail
avg_scores = df.groupby("Pass_Fail")[["Q1","Q2","Q3","Q4","Q5"]].mean()
avg_scores.plot(kind='bar', figsize=(8,6))
plt.title("Average Question Scores by Pass/Fail")
plt.ylabel("Average Score")
plt.xlabel("Pass/Fail")
plt.savefig("figures/avg_scores_per_question.png")
plt.close()

print("EDA complete!")
print("Summary saved to analysis/eda_summary.txt")
print("Figures saved in figures/ folder")

