import pandas as pd


class ModelSelector:

    def __init__(self):

        self.results = []

    def add_result(
        self,
        model_name,
        metrics
    ):

        self.results.append({

            'Model': model_name,

            'MAE': metrics['MAE'],

            'RMSE': metrics['RMSE'],

            'MAPE': metrics['MAPE']
        })

    def get_results_dataframe(self):

        results_df = pd.DataFrame(
            self.results
        )

        return results_df

    def get_best_model(self):

        results_df = (
            self.get_results_dataframe()
        )

        best_row = results_df.loc[
            results_df['RMSE'].idxmin()
        ]

        return best_row