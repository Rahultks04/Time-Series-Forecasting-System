import pandas as pd


def load_data(file_path):

    print("Loading dataset...")

    df = pd.read_excel(file_path)

    print("\nDataset Loaded Successfully")
    print(df.head())

    return df


def clean_data(df):

    print("\nCleaning dataset...")

    # Convert Date column to datetime
    df['Date'] = pd.to_datetime(df['Date'])

    # Remove extra spaces from State names
    df['State'] = df['State'].str.strip()

    # Sort by State and Date
    df = df.sort_values(['State', 'Date'])

    # Handle missing values
    df['Total'] = df['Total'].ffill()

    print("\nDataset Cleaned")

    return df


def aggregate_weekly_sales(df):

    print("\nAggregating Weekly Sales...")

    weekly_df = (
        df.groupby([
            'State',
            pd.Grouper(key='Date', freq='W')
        ])['Total']
        .sum()
        .reset_index()
    )

    print("\nWeekly Aggregation Complete")

    return weekly_df