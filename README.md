# 💳 Loan Default Risk Prediction

Live App: [Loan Default Risk Predictor](https://loan-default-prediction-akkbrgxvvo5idpxzguvgrr.streamlit.app/)

## Overview
A machine learning web application built with **Streamlit** and **scikit-learn** on the Home Credit dataset to estimate loan default risk using a trained Logistic Regression pipeline (`ROC-AUC: 0.746`).

## Features
- **Manual Applicant Form:** Adjust financial and demographic inputs to compute real-time default probability and risk bands.
- **Dataset Explorer:** Test predictions against real records from `application_train.csv` with ground-truth comparison.
- **Batch/Single CSV Upload:** Download the 121-feature template and score custom applicant CSV rows.
