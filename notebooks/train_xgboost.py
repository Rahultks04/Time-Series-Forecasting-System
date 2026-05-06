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

from app.models.xgboost_model import (
    XGBoostModel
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
# TRAIN / VALIDATION SPLIT
# ======================================

train_df, validation_df = (
    time_series_split(state_df)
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


# ======================================
# PREPARE FEATURES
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

print(X_train.head())

# ======================================
# TRAIN MODEL
# ======================================

model = XGBoostModel()

model.train(
    X_train,
    y_train
)


# ======================================
# PREDICT
# ======================================

predictions = model.predict(
    X_validation
)

print("\nPredictions:\n")

print(predictions[:5])

# ======================================
# EVALUATE MODEL
# ======================================

metrics = evaluate_model(
    y_validation,
    predictions
)

print("\nXGBoost Metrics:\n")

print(metrics)
