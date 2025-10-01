# analysis/visualizations_day5_6.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier

# Load dataset
df = pd.read_csv("data/clean/student_quiz_expanded1000_realistic.csv")

# -------------------------
# Day 5 – Basic Charts
# -------------------------

# 1. Pass/Fail distribution (Bar + Pie)
pass_fail_counts = df['Pass_Fail'].value_counts()
plt.figure(figsize=(6,4))
sns.barplot(x=pass_fail_counts.index, y=pass_fail_counts.values, palette='Set2')
plt.title('Pass/Fail Counts')
plt.ylabel('Number of Students')
plt.savefig('figures/pass_fail_bar.png')
plt.close()

plt.figure(figsize=(6,6))
plt.pie(pass_fail_counts.values, labels=pass_fail_counts.index, autopct='%1.1f%%', colors=['#66b3ff','#ff9999'])
plt.title('Pass/Fail Percentage')
plt.savefig('figures/pass_fail_pie.png')
plt.close()

# 2. Average score per question
questions = ['Q1','Q2','Q3','Q4','Q5']
avg_scores = df[questions].mean()
plt.figure(figsize=(6,4))
sns.barplot(x=questions, y=avg_scores.values, palette='Set3')
plt.title('Average Score per Question')
plt.ylabel('Average Score')
plt.ylim(0,5)
plt.savefig('figures/avg_scores.png')
plt.close()

# 3. Total Score Histogram
plt.figure(figsize=(6,4))
sns.histplot(df['Total_Score'], bins=10, kde=True, color='#99ff99')
plt.title('Total Score Distribution')
plt.xlabel('Total Score')
plt.ylabel('Number of Students')
plt.savefig('figures/total_score_hist.png')
plt.close()

# -------------------------
# Day 6 – Advanced Charts
# -------------------------

# 1. Correlation heatmap
plt.figure(figsize=(8,6))
corr = df[['Q1','Q2','Q3','Q4','Q5','Homework_Completion','Class_Participation','Total_Score']].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.savefig('figures/correlation_heatmap.png')
plt.close()

# 2. Stacked Bar: Pass/Fail by Q5 score
stack_data = df.groupby(['Q5','Pass_Fail']).size().unstack().fillna(0)
stack_data.plot(kind='bar', stacked=True, figsize=(6,4), colormap='Paired')
plt.title('Pass/Fail Count by Q5 Score')
plt.ylabel('Number of Students')
plt.savefig('figures/stacked_Q5.png')
plt.close()

# 3. Feature importance from RandomForest
features = ['Q1','Q2','Q3','Q4','Q5','Homework_Completion','Class_Participation']
X = df[features]
y = df['Pass_Fail'].map({'Fail':0,'Pass':1})
model = RandomForestClassifier(random_state=42)
model.fit(X,y)
importances = model.feature_importances_

plt.figure(figsize=(6,4))
sns.barplot(x=features, y=importances, palette='Set1')
plt.title('Feature Importance (RandomForest)')
plt.ylabel('Importance')
plt.ylim(0,1)
plt.savefig('figures/feature_importance.png')
plt.close()

print("All Day 5 & 6 visualizations generated in figures/ folder!")
