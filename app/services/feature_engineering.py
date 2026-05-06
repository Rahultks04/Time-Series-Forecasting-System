import pandas as pd
import holidays

def create_lag_features(df):

    print("\nCreating Lag Features...")

    lags = [1, 7, 30]

    for lag in lags:

        df[f'lag_{lag}'] = (
            df.groupby('State')['Total']
            .shift(lag)
        )

    return df

def create_rolling_features(df):

    print("\nCreating Rolling Features...")

    # Rolling Mean
    df['rolling_mean_7'] = (
        df.groupby('State')['Total']
        .transform(lambda x: x.rolling(7).mean())
    )

    df['rolling_mean_30'] = (
        df.groupby('State')['Total']
        .transform(lambda x: x.rolling(30).mean())
    )

    # Rolling Std
    df['rolling_std_7'] = (
        df.groupby('State')['Total']
        .transform(lambda x: x.rolling(7).std())
    )

    df['rolling_std_30'] = (
        df.groupby('State')['Total']
        .transform(lambda x: x.rolling(30).std())
    )

    return df
def create_calendar_features(df):

    print("\nCreating Calendar Features...")

    df['day_of_week'] = df['Date'].dt.dayofweek

    df['month'] = df['Date'].dt.month

    df['quarter'] = df['Date'].dt.quarter

    df['year'] = df['Date'].dt.year

    df['week_of_year'] = (
        df['Date']
        .dt
        .isocalendar()
        .week
        .astype(int)
    )

    return df

def create_holiday_feature(df):

    print("\nCreating Holiday Feature...")

    us_holidays = holidays.US()

    df['is_holiday'] = (
        df['Date']
        .isin(us_holidays)
        .astype(int)
    )

    return df

def create_all_features(df):

    df = create_lag_features(df)

    df = create_rolling_features(df)

    df = create_calendar_features(df)

    df = create_holiday_feature(df)

    print("\nDropping NaN Rows...")

    df = df.dropna()

    print("\nFeature Engineering Complete")

    return df

