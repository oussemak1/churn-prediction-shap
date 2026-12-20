# Customer Churn Prediction + SHAP + Web App

Predict which telecom customers are likely to leave, explain why with SHAP, and test any customer in a live web app.

**Live app:** https://churn-prediction-oussema.streamlit.app

![App](app_high_risk.png)

## Problem
Keeping a customer costs less than finding a new one. A telecom company wants to know which customers may leave and why, so it can act before they go.

## Data
[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (IBM sample data, Kaggle): 7,043 customers, 21 columns.
Cleaning: 11 new customers with an empty TotalCharges were removed (7,032 left). 26.6% of customers churned, so the classes are imbalanced.

## Exploration
- Month-to-month customers churn far more (~43%) than one-year (~11%) or two-year (~3%) customers.
- Fiber optic users churn more (~42%) than DSL users (~19%).
- Customers paying by electronic check churn the most (~45%).
- Nearly half of customers leave in their first 12 months; after 4 years, only ~10% leave.

## Models
Trained on 5,625 customers and tested on 1,407 customers the models never saw. Class weights balance the 26.6% churners. Recall is the main metric: a missed churner is a lost customer.

| Model | Recall | Precision | ROC AUC |
| --- | --- | --- | --- |
| **Logistic Regression** | **0.783** | 0.492 | **0.833** |
| Random Forest | 0.735 | 0.529 | 0.830 |
| Gradient Boosting | 0.759 | 0.511 | 0.828 |

Logistic Regression found 78% of the customers who really left and was chosen. The more complex models did not do better on this small dataset.
TotalCharges was removed because it is almost tenure × MonthlyCharges: performance stayed the same (AUC 0.835 → 0.833) and the explanations became clearer.

## Explanations with SHAP
Main churn drivers for all customers: short tenure, month-to-month contract and fiber optic. Two-year contracts and long tenure protect.

![SHAP global](shap_global.png)

MonthlyCharges shows a negative effect because the bill is mostly explained by services already in the model (fiber, streaming): read it together with InternetService.

Why one customer has a 94% risk:

![SHAP one customer](shap_client.png)

## Web app
Choose the contract, tenure, monthly bill, internet service and payment method: the app shows the churn risk and a SHAP chart with the reasons.
- Month-to-month, 12 months, fiber optic, electronic check: **81%** risk.
- Two-year contract, 60 months, DSL, credit card: **4%** risk.

![Low risk](app_low_risk.png)

## Files
- `churn_prediction.ipynb`: cleaning, exploration, models and SHAP (Python)
- `app.py`: Streamlit web app
- `model.joblib`, `defaults.joblib`, `background.joblib`: saved model and data used by the app
- `requirements.txt`: libraries for the app

## Tools
Python (pandas, scikit-learn, SHAP, matplotlib), Streamlit, Google Colab
