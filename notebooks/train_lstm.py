from app.services.preprocessing import (
    load_data,
    clean_data,
    aggregate_weekly_sales
)

from app.services.feature_engineering import (
    create_all_features
)

from app.services.evaluation import (
    evaluate_model
)

from app.models.lstm_model import (
    LSTMModel
)

# ======================================
# LOAD DATA
# ======================================

df = load_data(
    'data/sales_data.xlsx'
)

# ======================================
# CLEAN DATA
# ======================================

df = clean_data(df)

# ======================================
# AGGREGATE WEEKLY
# ======================================

weekly_df = aggregate_weekly_sales(df)

# ======================================
# FEATURE ENGINEERING
# ======================================

weekly_df = create_all_features(
    weekly_df
)

# ======================================
# SELECT STATE
# ======================================

state_name = 'California'

state_df = weekly_df[
    weekly_df['State'] == state_name
].copy()

print(f"\nSelected State: {state_name}")

print(state_df.shape)

# ======================================
# PREPARE LSTM DATA
# ======================================

model = LSTMModel()

series = state_df[
    'Total'
].values

X, y = model.prepare_data(
    series
)

# ======================================
# TRAIN / TEST SPLIT
# ======================================

split_index = int(
    len(X) * 0.8
)

X_train = X[:split_index]

y_train = y[:split_index]

X_test = X[split_index:]

y_test = y[split_index:]

# ======================================
# TRAIN MODEL
# ======================================

model.train(
    X_train,
    y_train
)

# ======================================
# PREDICT
# ======================================

predictions = model.predict(
    X_test
)

print("\nPredictions Shape:")

print(predictions.shape)

y_test_original = (
    model.scaler.inverse_transform(
        y_test
    )
)

# ======================================
# EVALUATE MODEL
# ======================================

metrics = evaluate_model(

    y_test_original,

    predictions
)

print("\nLSTM Metrics:\n")

print(metrics)

