import joblib

import pandas as pd

import numpy as np

import json

from datetime import timedelta

import os

def get_best_model_name(
    state_name
):

    with open(

        'app/trained_models/model_registry.json',

        'r'

    ) as file:

        registry = json.load(file)

    if state_name not in registry:

        raise ValueError(

            f'No model registered '

            f'for {state_name}'
        )

    return registry[state_name]


from app.config import (
    MODEL_DIRECTORY
)

def load_model(
    state_name,
    model_name
):

    model_path = os.path.join(

        MODEL_DIRECTORY,

        f'{state_name}_{model_name}.pkl'
    )

    if not os.path.exists(model_path):

        raise FileNotFoundError(

            f'Model not found: {model_path}'
        )

    model = joblib.load(
        model_path
    )

    print(f"\nLoaded Model: {model_path}")

    return model


def generate_future_dates(

    last_date,

    periods=8
):

    future_dates = []

    current_date = last_date

    for _ in range(periods):

        current_date = (

            current_date +

            timedelta(weeks=1)
        )

        future_dates.append(
            current_date
        )

    return future_dates

def forecast_with_prophet(

    model,

    periods=8
):

    print("\nGenerating Future Forecasts...")

    future = model.model.make_future_dataframe(

        periods=periods,

        freq='W'
    )

    forecast = model.model.predict(
        future
    )

    results = forecast[[

        'ds',

        'yhat'

    ]].tail(periods)

    results.columns = [

        'Date',

        'Forecast'
    ]

    return results

def generate_forecast(

    state_name,

    periods=8
):

    model_name = (
        get_best_model_name(
            state_name
        )
    )

    model = load_model(

        state_name,

        model_name
    )

    if model_name == 'Prophet':

        forecasts = (
            forecast_with_prophet(

                model,

                periods
            )
        )

        return {

            'model': model_name,

            'forecast': forecasts
        }

    else:

        raise ValueError(

            f'{model_name} forecasting '

            f'not implemented yet'
        )
