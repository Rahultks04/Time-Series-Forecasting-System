from xgboost import XGBRegressor


class XGBoostModel:

    def __init__(self):

        self.model = XGBRegressor(

            n_estimators=200,

            learning_rate=0.05,

            max_depth=6,

            subsample=0.8,

            colsample_bytree=0.8,

            random_state=42
        )

    def train(self, X_train, y_train):

        print("\nTraining XGBoost Model...")

        self.model.fit(
            X_train,
            y_train
        )

        print("\nXGBoost Training Complete")

    def predict(self, X_test):

        predictions = self.model.predict(
            X_test
        )

        return predictions
    