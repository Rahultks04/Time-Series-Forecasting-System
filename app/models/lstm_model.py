import numpy as np

from sklearn.preprocessing import (
    MinMaxScaler
)

from tensorflow.keras.models import (
    Sequential
)

from tensorflow.keras.layers import (
    LSTM,
    Dense
)

class LSTMModel:

    def __init__(self):

        self.model = None

        self.scaler = MinMaxScaler()

    def prepare_data(
        self,
        data,
        sequence_length=30
    ):

        print("\nPreparing LSTM Sequences...")

        # Convert to numpy
        data = np.array(data)

        # Scale data
        scaled_data = (
            self.scaler.fit_transform(
                data.reshape(-1, 1)
            )
        )

        X = []

        y = []

        for i in range(
            sequence_length,
            len(scaled_data)
        ):

            X.append(
                scaled_data[
                    i-sequence_length:i
                ]
            )

            y.append(
                scaled_data[i]
            )

        X = np.array(X)

        y = np.array(y)

        print("\nSequence Preparation Complete")

        print("X Shape:", X.shape)

        print("y Shape:", y.shape)

        return X, y

    def build_model(
        self,
        input_shape
    ):

        print("\nBuilding LSTM Model...")

        self.model = Sequential([

            LSTM(
                64,
                return_sequences=True,
                input_shape=input_shape
            ),

            LSTM(32),

            Dense(1)
        ])

        self.model.compile(

            optimizer='adam',

            loss='mse'
        )

        print("\nLSTM Model Built")

    def train(
        self,
        X_train,
        y_train
    ):

        self.build_model(

            (
                X_train.shape[1],
                X_train.shape[2]
            )
        )

        print("\nTraining LSTM Model...")

        self.model.fit(

            X_train,

            y_train,

            epochs=20,

            batch_size=16,

            verbose=1
        )

        print("\nLSTM Training Complete")

    def predict(
        self,
        X_test
    ):

        predictions = (
            self.model.predict(
                X_test
            )
        )

        # Convert back to original scale
        predictions = (
            self.scaler.inverse_transform(
                predictions
            )
        )

        return predictions