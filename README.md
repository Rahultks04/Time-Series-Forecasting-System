# End-to-End Time Series Forecasting System

A production-style forecasting backend system that predicts the next 8 weeks of sales for each state using multiple forecasting algorithms and exposes predictions through a REST API.

## Features

- Multi-model forecasting:
  - SARIMA
  - Facebook Prophet
  - XGBoost
  - LSTM

- Automated model comparison
- Best-model selection
- Multi-state forecasting
- Feature engineering pipeline
- Future 8-week forecasting
- FastAPI backend service
- Interactive Swagger API docs

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- TensorFlow / Keras
- Prophet
- Statsmodels
- FastAPI

## Forecasting Features

- Lag features
- Rolling statistics
- Calendar features
- Holiday flags
- Time-series validation split

## API Example

GET:

/forecast?state=California

Returns:

- Forecasted sales
- Future weekly dates
- Selected best model

## Run API

uvicorn app.api.main:app --reload
