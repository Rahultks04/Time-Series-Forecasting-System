from prophet import Prophet


class ProphetModel:

    def __init__(self):

        self.model = Prophet(

            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False
        )

    def train(self, train_df):

        print("\nTraining Prophet Model...")

        prophet_df = train_df.reset_index()[[
            'Date',
            'Total'
        ]]

        prophet_df.columns = ['ds', 'y']

        # Add US holidays
        self.model.add_country_holidays(
            country_name='US'
        )

        self.model.fit(prophet_df)

        print("\nProphet Training Complete")

    def predict(self, periods):

        future = self.model.make_future_dataframe(

            periods=periods,

            # VERY IMPORTANT
            freq='W'
        )

        forecast = self.model.predict(
            future
        )

        return forecast[[
            'ds',
            'yhat'
        ]].tail(periods)