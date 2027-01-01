# Customer Behaviour and Demand Prediction System

A machine learning dashboard that turns retail transaction data into insights on customers and product demand.

**Live demo:** (https://customer-demand-prediction-karan.streamlit.app/)

## Features
- Business overview: customers, revenue, churn rate and daily sales
- Customer segmentation using K-Means on RFM data
- Churn risk prediction
- Customer value estimation
- Product demand forecasting
- Model comparison results

## Models

| Task | Selected model | Test performance |
|---|---|---|
| Churn prediction | SVM | Accuracy 71%, F1 0.74 |
| Customer value | Neural network (MLP) | R² 0.97 |
| Demand forecasting | Random Forest | R² 0.27, MAE 33 units |

## Tech Stack
Python, pandas, NumPy, scikit-learn, Plotly, Streamlit

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Dataset
[Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), UCI Machine Learning Repository (CC BY 4.0).

## Limitations
- Churn is defined as no purchase in the last 90 days.
- Customer value reflects historical spend, not future lifetime value.
- Demand forecasts are approximate and cover 50 products.

## Authors
Developed by Karan Kumar
