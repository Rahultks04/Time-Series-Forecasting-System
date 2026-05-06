from fastapi import (

    FastAPI,

    HTTPException
)

from app.services.forecast_service import (
    generate_forecast
)

app = FastAPI(

    title='Sales Forecasting API',

    description='8-Week Sales Forecast API',

    version='1.0'
)

@app.get("/")
def home():

    return {

        "message":

        "Sales Forecasting API Running"
    }


@app.get("/forecast")
def forecast(

    state: str,

    periods: int = 8
):

    try:

        result = generate_forecast(

            state_name=state,

            periods=periods
        )

        forecast_df = result['forecast']

        response = {

            "state": state,

            "model": result['model'],

            "periods": periods,

            "forecasts": (

                forecast_df
                .to_dict(
                    orient='records'
                )
            )
        }

        return response

    except Exception as e:

        raise HTTPException(

            status_code=500,

            detail=str(e)
        )

