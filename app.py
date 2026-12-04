from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from model_pipeline import load_model, predict


app = FastAPI(
    title="Iris Prediction API",
    description="API REST pour prédire les espèces Iris",
    version="1.0"
)


# Charger le modèle
try:
    model = load_model()
except Exception as e:
    raise RuntimeError(
        f"Erreur lors du chargement du modèle : {e}"
    )


class IrisFeatures(BaseModel):

    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float



@app.get("/")
def home():

    return {
        "message": "Bienvenue dans l'API Iris",
        "documentation": "/docs"
    }



@app.post("/predict")
def predict_species(data: IrisFeatures):

    try:

        features = [
            data.sepal_length,
            data.sepal_width,
            data.petal_length,
            data.petal_width
        ]


        prediction = predict(
            model,
            features
        )


        iris_classes = {
            0: "Iris Setosa",
            1: "Iris Versicolor",
            2: "Iris Virginica"
        }


        return {
            "prediction": prediction,
            "species": iris_classes[prediction]
        }


    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
