import json
import joblib

from app.models.arima_model import (
    ARIMAModel
)

from app.models.prophet_model import (
    ProphetModel
)

from app.models.xgboost_model import (
    XGBoostModel
)

from app.models.lstm_model import (
    LSTMModel
)

from app.services.evaluation import (
    evaluate_model
)

from app.services.model_selector import (
    ModelSelector
)

from app.services.data_split import (
    time_series_split
)

FEATURE_COLUMNS = [

    'lag_1',

    'lag_7',

    'lag_30',

    'rolling_mean_7',

    'rolling_std_7',

    'rolling_mean_30',

    'rolling_std_30',

    'day_of_week',

    'month',

    'quarter',

    'year',

    'week_of_year',

    'is_holiday'
]

def save_model(
    model,
    state_name,
    model_name
):

    save_path = (

        f'app/trained_models/'

        f'{state_name}_{model_name}.pkl'
    )

    joblib.dump(
        model,
        save_path
    )

    print(f"\nSaved Model: {save_path}")


def train_models_for_state(

    state_df,

    state_name
):

    print(

        f'\nTraining Models for {state_name}'
    )

    selector = ModelSelector()

    # ======================================
    # SPLIT DATA
    # ======================================

    train_df, validation_df = (

        time_series_split(state_df)
    )

    # ======================================
    # SARIMA
    # ======================================

    sarima_model = ARIMAModel()

    sarima_model.train(
        train_df['Total']
    )

    sarima_predictions = (
        sarima_model.predict(
            len(validation_df)
        )
    )

    sarima_metrics = evaluate_model(

        validation_df['Total'],

        sarima_predictions
    )

    selector.add_result(
        'SARIMA',
        sarima_metrics
    )

        # ======================================
    # PROPHET
    # ======================================

    prophet_model = ProphetModel()

    prophet_model.train(
        train_df
    )

    prophet_predictions = (
        prophet_model.predict(
            len(validation_df)
        )
    )

    prophet_metrics = evaluate_model(

        validation_df['Total'].values,

        prophet_predictions[
            'yhat'
        ].values
    )

    selector.add_result(
        'Prophet',
        prophet_metrics
    )

        # ======================================
    # XGBOOST
    # ======================================

    X_train = train_df[
        FEATURE_COLUMNS
    ]

    y_train = train_df[
        'Total'
    ]

    X_validation = validation_df[
        FEATURE_COLUMNS
    ]

    y_validation = validation_df[
        'Total'
    ]

    xgb_model = XGBoostModel()

    xgb_model.train(
        X_train,
        y_train
    )

    xgb_predictions = (
        xgb_model.predict(
            X_validation
        )
    )

    xgb_metrics = evaluate_model(

        y_validation,

        xgb_predictions
    )

    selector.add_result(
        'XGBoost',
        xgb_metrics
    )

        # ======================================
    # LSTM
    # ======================================

    lstm_model = LSTMModel()

    series = state_df[
        'Total'
    ].values

    X, y = lstm_model.prepare_data(
        series
    )

    split_index = int(
        len(X) * 0.8
    )

    X_train_lstm = X[:split_index]

    y_train_lstm = y[:split_index]

    X_test_lstm = X[split_index:]

    y_test_lstm = y[split_index:]

    lstm_model.train(
        X_train_lstm,
        y_train_lstm
    )

    lstm_predictions = (
        lstm_model.predict(
            X_test_lstm
        )
    )

    y_test_original = (
        lstm_model.scaler
        .inverse_transform(
            y_test_lstm
        )
    )

    lstm_metrics = evaluate_model(

        y_test_original,

        lstm_predictions
    )

    selector.add_result(
        'LSTM',
        lstm_metrics
    )

        # ======================================
    # BEST MODEL
    # ======================================

    results_df = (
        selector.get_results_dataframe()
    )

    print("\nResults Table:\n")

    print(results_df)

    best_model = (
        selector.get_best_model()
    )

    print("\nBest Model:\n")

    print(best_model)

    best_model_name = (
        best_model['Model']
    )

    if best_model_name == 'SARIMA':

        save_model(
            sarima_model,
            state_name,
            'SARIMA'
        )

    elif best_model_name == 'Prophet':

        save_model(
            prophet_model,
            state_name,
            'Prophet'
        )

    elif best_model_name == 'XGBoost':

        save_model(
            xgb_model,
            state_name,
            'XGBoost'
        )

    elif best_model_name == 'LSTM':

        lstm_model.model.save(

            f'app/trained_models/'
            f'{state_name}_LSTM.h5'
        )

        print("\nSaved LSTM Model")

    return best_model

def train_all_states(df):

    all_states = df[
        'State'
    ].unique()

    all_results = {}

    model_registry = {}

    for state in all_states:

        state_df = df[
            df['State'] == state
        ].copy()

        state_df = state_df.set_index(
            'Date'
        )

        state_df = state_df.asfreq('W')

        state_df['Total'] = (
            state_df['Total']
            .interpolate()
        )

        best_model = (
            train_models_for_state(

                state_df,

                state
            )
        )

        model_registry[state] = (
        best_model['Model']
        )

    with open(

        'app/trained_models/model_registry.json',
    
        'w'
    
    ) as file:
    
        json.dump(

            model_registry,
    
            file,
    
            indent=4
        )

    print("\nModel Registry Saved")
        

    return all_results

