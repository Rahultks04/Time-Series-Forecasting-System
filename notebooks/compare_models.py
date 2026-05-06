import numpy as np
from app.services.model_selector import (
    ModelSelector
)

selector = ModelSelector()

# ======================================
# ADD MODEL RESULTS
# ======================================

selector.add_result(

    'SARIMA',

    {
        'MAE': 302315325.16707784,
        'RMSE': np.float64(369250668.2464044),
        'MAPE': 0.2661814616534054
    }
)

selector.add_result(

    'Prophet',

    {
        'MAE': 214483056.3819041,
        'RMSE': np.float64(265335894.520249),
        'MAPE': 0.1956412228832527
    }
)

selector.add_result(

    'XGBoost',

    {
        'MAE': 356064441.7185185,
        'RMSE': np.float64(497269685.0384623),
        'MAPE': 0.37720068880911733
    }
)

selector.add_result(

    'LSTM',

    {
        'MAE': 212411119.84285718,
        'RMSE': np.float64(295110685.1945087),
        'MAPE': 0.2169574642857141
    }
)

# ======================================
# SHOW RESULTS
# ======================================

results_df = (
    selector.get_results_dataframe()
)

print("\nModel Comparison Table:\n")

print(results_df)

# ======================================
# BEST MODEL
# ======================================

best_model = (
    selector.get_best_model()
)

print("\nBest Model:\n")

print(best_model)

