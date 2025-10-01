\# Insights \& Discussion (Day 13)



\## Key findings

1\. \*\*Hardest questions\*\*  

&nbsp;  - Q5 and Q2 show lower average scores (means around 3.42 and 3.48 respectively), indicating these items are most difficult for students in the dataset.



2\. \*\*Most predictive features\*\*  

&nbsp;  - Total\_Score (expected) along with Q5 and Q4 appear most correlated with Pass/Fail.

&nbsp;  - Random Forest / feature importance and correlation heatmap both indicate Q5 has strong predictive power.



3\. \*\*Model performance \& interpretation\*\*  

&nbsp;  - Neural Network achieved the best accuracy (0.97). RF and XGBoost perform similarly (≈0.93).  

&nbsp;  - The models have higher precision/recall for the majority class (Pass); the minority class (Fail) has slightly lower recall — work remains to improve sensitivity for failing students (e.g., class-weighting, oversampling).



4\. \*\*Limitations\*\*

&nbsp;  - Current dataset is synthetic/realistic; results should be validated on true student-collected data.

&nbsp;  - Minority class imbalance influences metrics; additional techniques (SMOTE, class weights) should be applied before final claims.



\## Practical implications

\- Interventions should focus on material/concepts tested in Q5 and Q2.

\- Homework completion and participation correlate with better outcomes — suggest teacher interventions to raise these areas.



\## Next steps (Phase 4+)

\- Validate on a real dataset (Kaggle/UCI or school survey).

\- Tune model for improved fail-class recall (class weighting, SMOTE).

\- Deploy demo and prepare for publication/competition submissions.



