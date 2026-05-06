def time_series_split(df, split_ratio=0.8):

    print("\nPerforming Time Series Split...")

    split_index = int(len(df) * split_ratio)

    train_df = df.iloc[:split_index]

    validation_df = df.iloc[split_index:]

    print(f"\nTraining Rows: {len(train_df)}")

    print(f"Validation Rows: {len(validation_df)}")

    return train_df, validation_df