from app.services.forecast_service import (
    generate_forecast
)

# ======================================
# GENERATE FORECAST
# ======================================

forecast_df = generate_forecast(

    state_name='California',

    model_name='Prophet',

    periods=8
)

print("\n8 Week Forecast:\n")

print(forecast_df)

