from fastapi import FastAPI
from app.api.routes.forecast import router

app = FastAPI()

app.include_router(router)


@app.get('/')
def home():
    return {
        'message': 'Forecasting API Running'
    }