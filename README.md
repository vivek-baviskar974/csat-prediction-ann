# CSAT Prediction using ANN

This project predicts the customer satisfaction score (1 to 5) for Shopzilla support contacts. The main aim is to find customers who may be unhappy (score 1 or 2).

## Problem Statement
Only customers who answer the survey give a score. A model can help the support team spot risky contacts and act early.

## Dataset
One month of customer support data from Shopzilla, with channel, category, remarks, response time, agent details and CSAT score. It is in the `data` folder.

## Steps Followed
1. Data cleaning and feature engineering
2. EDA with 15 charts
3. Hypothesis testing
4. Preprocessing
5. Logistic Regression, Random Forest and ANN
6. Local deployment

## Results
AUC for finding low scores on test data:

| Model | Without remark | With remark |
| --- | --- | --- |
| ANN | 0.726 | 0.815 |
| Logistic Regression | 0.708 | 0.804 |
| Random Forest | 0.701 | 0.781 |

ANN did best, but only slightly better than Logistic Regression.

## Tools Used
Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, TensorFlow

## How to Run
Extract `models.zip` in the project folder, then run:

```
python -m venv venv
venv\Scripts\python -m pip install -r models\requirements.txt
venv\Scripts\python predict.py
```

## Limitations
- Data covers only one month.
- Scores 2, 3 and 4 are hard to predict.

## Author
Vivek Baviskar
