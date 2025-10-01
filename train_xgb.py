import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score

df = pd.read_csv("data/clean/student_quiz_expanded1000_realistic.csv")

X = df[['Q1','Q2','Q3','Q4','Q5','Homework_Completion','Class_Participation']]
y = df['Pass_Fail'].map({'Pass':1,'Fail':0})

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
xgb.fit(X_train, y_train)

y_pred = xgb.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

with open("analysis/xgb_results.txt", "w") as f:
    f.write("Accuracy: " + str(accuracy_score(y_test, y_pred)) + "\n")
    f.write(classification_report(y_test, y_pred))
