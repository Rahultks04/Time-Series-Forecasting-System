from statsmodels.tsa.statespace.sarimax import SARIMAX


class ARIMAModel:

    def __init__(self):

        self.model = None

    def train(self, train_series):

        print("\nTraining ARIMA/SARIMA Model...")

        self.model = SARIMAX(
            train_series,

            # ARIMA parameters
            order=(1, 1, 1),

            # SARIMA seasonal parameters
            seasonal_order=(1, 1, 1, 52),

            enforce_stationarity=False,
            enforce_invertibility=False
        ).fit(disp=False)

        print("\nARIMA Training Complete")

    def predict(self, steps):

        predictions = self.model.forecast(
            steps=steps
        )

        return predictions