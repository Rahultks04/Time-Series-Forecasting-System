from app.services.preprocessing import (

    load_data,

    clean_data,

    aggregate_weekly_sales
)

from app.services.feature_engineering import (
    create_all_features
)

from app.services.training_pipeline import (
    train_all_states
)

# ======================================
# LOAD DATA
# ======================================

print("\nLoading Dataset...")

df = load_data(
    'data/sales_data.xlsx'
)

# ======================================
# CLEAN DATA
# ======================================

print("\nCleaning Dataset...")

df = clean_data(df)

# ======================================
# WEEKLY AGGREGATION
# ======================================

print("\nAggregating Weekly Sales...")

weekly_df = (
    aggregate_weekly_sales(df)
)

# ======================================
# FEATURE ENGINEERING
# ======================================

print("\nGenerating Features...")

weekly_df = (
    create_all_features(
        weekly_df
    )
)

# ======================================
# SAVE FEATURE DATASET
# ======================================

weekly_df.to_csv(

    'data/final_features.csv',

    index=False
)

# ======================================
# TRAIN ALL STATES
# ======================================

print("\nTraining All States...")

results = train_all_states(
    weekly_df
)

print("\nTraining Complete!")

print(results)

