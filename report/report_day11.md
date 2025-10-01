\# AI Homework — Report (Day 11)



\## 1. Introduction

This project investigates how students perform on short quizzes and builds models to predict Pass/Fail. The goal is to combine EDA, predictive modeling, and an interactive demo to produce actionable insights for educators and to prepare for competitions/publication.



\## 2. Methodology

\- Data: synthetic expanded dataset (1000 rows, realistic) located at `data/clean/student\_quiz\_expanded1000\_realistic.csv`.

\- Features: Q1–Q5 (quiz scores), Homework\_Completion, Class\_Participation, Total\_Score (sum).

\- Target: `Pass\_Fail` (Pass=1 / Fail=0).

\- Models: Baseline logistic/regression (baseline), Random Forest, XGBoost, Neural Network (Keras/TensorFlow).

\- Train/test split: 80/20, random\_state=42.

\- Evaluation: accuracy, precision, recall, f1-score; cross-validation will be applied later.



\## 3. Dataset summary

\- Rows: 1000 (synthetic realistic).

\- Features: Q1, Q2, Q3, Q4, Q5, Homework\_Completion, Class\_Participation, Total\_Score, Pass\_Fail.

\- Basic stats: (see `analysis/eda\_summary.txt` for full summary).



\## 4. Model results (summary)

Model performance (accuracy):

\- Baseline: 0.93

\- Random Forest: 0.93

\- XGBoost: 0.925

\- Neural Network: 0.97



Detailed metrics and classification reports are in `analysis/`:

\- `analysis/model\_comparison.csv`

\- `analysis/baseline\_results.txt`

\- `analysis/rf\_results.txt`

\- `analysis/xgb\_results.txt`

\- `analysis/nn\_results.txt`  (if not present, run `python train\_nn.py > analysis/nn\_results.txt`)





