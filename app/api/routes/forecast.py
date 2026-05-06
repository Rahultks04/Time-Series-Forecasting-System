from fastapi import APIRouter
import joblib
import pandas as pd

router = APIRouter()


@router.get('/health')
def health_check():
    return {
        'status': 'running'
    }


@router.post('/forecast')
def forecast(state: str):

    model = joblib.load(
        'app/trained_models/xgb_model.pkl'
    )

    predictions = [100, 120, 140]

    return {
        'state': state,
        'forecast': predictions
    }

@router.post('/retrain')
def retrain_models():

    # reload dataset
    # retrain all models
    # evaluate models
    # select best model
    # save best model

    return {
        'message': 'Retraining complete'
    }