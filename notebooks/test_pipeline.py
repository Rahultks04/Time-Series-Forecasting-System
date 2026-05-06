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
# AGGREGATE WEEKLY SALES
# ======================================

weekly_df = aggregate_weekly_sales(df)

weekly_df = create_all_features(
    weekly_df
)

# ======================================
# DISPLAY RESULTS
# ======================================

print("\nFinal Weekly Data:\n")

print(weekly_df.head())

print("\nShape of Weekly Dataset:")

print(weekly_df.shape)



print("\nColumns After Feature Engineering:\n")

print(weekly_df.columns)

print("\nFinal Dataset Shape:")

print(weekly_df.shape)


# ======================================
# TIME SERIES SPLIT
# ======================================

train_df, validation_df = time_series_split(
    weekly_df
)

print("\nTrain Shape:")

print(train_df.shape)

print("\nValidation Shape:")

print(validation_df.shape)