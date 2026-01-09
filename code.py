# ============================================================
# Predicting Learner Churn in Online Training Platforms
# Explainable BI Framework for Early Interventions
# FINAL – Robust, Warning-Free, Defense-Ready
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, average_precision_score
)
from scipy.stats import ttest_ind

# ------------------------------------------------------------
# 1. Load Dataset
# ------------------------------------------------------------
df = pd.read_csv("digital_edu_cloud_churn_dataset.csv")
df.columns = df.columns.str.strip().str.lower()
df['week_start'] = pd.to_datetime(df['week_start'])
df.drop_duplicates(inplace=True)

print("Detected columns:\n", df.columns.tolist())

# ------------------------------------------------------------
# 2. Detect Learner ID Column (OR CREATE ONE)
# ------------------------------------------------------------
ID_COL = next(
    (c for c in df.columns if c in ['user_id', 'learner_id', 'student_id', 'id']),
    None
)

if ID_COL is None:
    df['learner_id'] = np.arange(1, len(df) + 1)
    ID_COL = 'learner_id'
    print("No ID column found → synthetic learner_id created")
else:
    print("Using ID column:", ID_COL)

# ------------------------------------------------------------
# 3. Detect Available Feature Columns
# ------------------------------------------------------------
INACTIVITY_COL = 'inactivity_days'

QUIZ_COL = next(
    (c for c in df.columns if 'quiz' in c and 'score' in c),
    None
)

PROGRESS_COL = next(
    (c for c in df.columns if 'progress' in c),
    None
)

print("\nFeature mapping:")
print("Inactivity:", INACTIVITY_COL)
print("Quiz Score:", QUIZ_COL)
print("Progress :", PROGRESS_COL)

# ------------------------------------------------------------
# 4. Data Cleaning
# ------------------------------------------------------------
numeric_cols = df.select_dtypes(include=[np.number]).columns
df[numeric_cols] = df[numeric_cols].fillna(0)
df['churn_10d'] = df['churn_10d'].astype(int)

# ------------------------------------------------------------
# 5. Feature Engineering (Robust)
# ------------------------------------------------------------
df['high_inactivity'] = (df[INACTIVITY_COL] >= 7).astype(int)

if QUIZ_COL:
    df['low_quiz_score'] = (df[QUIZ_COL] < 60).astype(int)
else:
    df['low_quiz_score'] = 0

if PROGRESS_COL:
    df['low_progress'] = (df[PROGRESS_COL] < 50).astype(int)
else:
    df['low_progress'] = 0

features = [INACTIVITY_COL, 'high_inactivity', 'low_quiz_score', 'low_progress']

if QUIZ_COL:
    features.insert(1, QUIZ_COL)
if PROGRESS_COL:
    features.insert(2, PROGRESS_COL)

# ------------------------------------------------------------
# 6. Time-Based Train/Test Split (SAFE COPY)
# ------------------------------------------------------------
weeks = sorted(df['week_start'].unique())
train_weeks = weeks[:-2]
test_weeks = weeks[-2:]

train_df = df[df['week_start'].isin(train_weeks)].copy()
test_df  = df[df['week_start'].isin(test_weeks)].copy()

X_train = train_df[features]
X_test  = test_df[features]
y_train = train_df['churn_10d']
y_test  = test_df['churn_10d']

# ------------------------------------------------------------
# 7. Rule-Based Churn Risk Model
# ------------------------------------------------------------
def churn_risk_score(row):
    score = 0
    score += 0.35 * row[INACTIVITY_COL]

    if QUIZ_COL:
        score -= 0.20 * row[QUIZ_COL]

    if PROGRESS_COL:
        score -= 0.10 * row[PROGRESS_COL]

    score += 1.2 * row['high_inactivity']
    score += 0.8 * row['low_quiz_score']
    score += 0.6 * row['low_progress']
    return score


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


test_df.loc[:, 'risk_score_raw'] = test_df.apply(churn_risk_score, axis=1)
test_df.loc[:, 'churn_probability'] = sigmoid(test_df['risk_score_raw'])
test_df.loc[:, 'prediction'] = (test_df['churn_probability'] >= 0.5).astype(int)

# ------------------------------------------------------------
# 8. Model Evaluation
# ------------------------------------------------------------
print("\n--- Model Evaluation ---")
print("Accuracy :", accuracy_score(y_test, test_df['prediction']))
print("Precision:", precision_score(y_test, test_df['prediction']))
print("Recall   :", recall_score(y_test, test_df['prediction']))
print("F1-score :", f1_score(y_test, test_df['prediction']))
print("PR-AUC   :", average_precision_score(y_test, test_df['churn_probability']))

# ------------------------------------------------------------
# 9. Recall@Top-K (Top 10%)
# ------------------------------------------------------------
K = int(0.10 * len(test_df))
top_k = test_df.sort_values('churn_probability', ascending=False).head(K)

recall_at_k = top_k['churn_10d'].sum() / y_test.sum()
print("Recall@Top10%:", recall_at_k)

# ------------------------------------------------------------
# 10. Hypothesis Testing
# ------------------------------------------------------------
churned = test_df[test_df['churn_10d'] == 1][INACTIVITY_COL]
active  = test_df[test_df['churn_10d'] == 0][INACTIVITY_COL]

t_stat, p_value = ttest_ind(churned, active, equal_var=False)
print("\nT-test p-value:", p_value)

# ------------------------------------------------------------
# 11. SHAP Explainability
# ------------------------------------------------------------
explainer = shap.Explainer(
    lambda x: sigmoid(np.sum(x, axis=1)),
    X_train.values
)

shap_values = explainer(X_test.values)

plt.figure()
shap.summary_plot(shap_values, X_test, show=False)
plt.savefig("figure_shap_summary.png", bbox_inches="tight")
plt.close()

# ------------------------------------------------------------
# 12. Charts for Documentation
# ------------------------------------------------------------
plt.figure()
df['churn_10d'].value_counts().plot(kind='bar')
plt.title("Churn Class Distribution")
plt.savefig("figure_class_balance.png")
plt.close()

plt.figure()
plt.hist(test_df['churn_probability'], bins=20)
plt.title("Churn Probability Distribution")
plt.savefig("figure_risk_distribution.png")
plt.close()

weekly_churn = df.groupby('week_start')['churn_10d'].mean()
plt.figure()
weekly_churn.plot()
plt.title("Weekly Churn Trend")
plt.savefig("figure_weekly_trend.png")
plt.close()

# ------------------------------------------------------------
# 13. Weekly Risk List Export (SAFE)
# ------------------------------------------------------------
risk_list = test_df.sort_values(
    'churn_probability', ascending=False
)[[ID_COL, 'week_start', 'churn_probability']]

risk_list.to_csv("weekly_churn_risk_list.csv", index=False)

print("\n✅ Final pipeline executed successfully.")
