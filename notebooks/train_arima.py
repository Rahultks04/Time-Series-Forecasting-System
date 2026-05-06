from app.services.preprocessing import (
    load_data,
    clean_data,
    aggregate_weekly_sales
)

from app.services.feature_engineering import (
    create_all_features
)

from app.services.data_split import (
    time_series_split
)

from app.services.evaluation import (
    evaluate_model
)

from app.models.arima_model import (
    ARIMAModel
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
# SELECT ONE STATE
# ======================================

state_name = 'California'

state_df = weekly_df[
    weekly_df['State'] == state_name
].copy()

state_df = state_df.set_index('Date')

state_df = state_df.asfreq('W')

state_df['Total'] = state_df['Total'].ffill()



print(f"\nSelected State: {state_name}")

print(state_df.shape)

print(weekly_df['State'].unique())

# ======================================
# TRAIN / VALIDATION SPLIT
# ======================================

train_df, validation_df = time_series_split(
    state_df
)

# ======================================
# TRAIN MODEL
# ======================================

model = ARIMAModel()

model.train(
    train_df['Total']
)

# ======================================
# PREDICT
# ======================================

predictions = model.predict(
    len(validation_df)
)

print("\nPredictions:\n")

print(predictions.head())


# ======================================
# EVALUATE MODEL
# ======================================

metrics = evaluate_model(
    validation_df['Total'],
    predictions
)

print("\nARIMA Metrics:\n")

print(metrics)
