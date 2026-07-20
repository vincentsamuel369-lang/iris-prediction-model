from fastapi import FastAPI
import joblib  # or pickle
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
#C:\Users\HP\anaconda3\python.exe -m uvicorn app_jolib:api --reload --app-dir "C:\Users\HP\Downloads\code\Notzero\python\practise projects"
model = joblib.load(r"C:\Users\HP\Downloads\iris_model")
api = FastAPI()

api.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # allows requests from any origin (fine for local testing)
    allow_methods=["*"],
    allow_headers=["*"],
)

species_names = ["setosa", "versicolor", "virginica"]
class IrisInput(BaseModel):
    
    SepalLengthCM: float
    SepalWidthCM: float
    PetalLengthCM:float
    PetalWidthCM:float

@api.post("/predict-species")
def predict_species(iris_input: IrisInput):
    features = [[
        
        iris_input.SepalLengthCM,
        iris_input.SepalWidthCM,
        iris_input.PetalLengthCM,
        iris_input.PetalWidthCM
    ]]
    prediction = model.predict(features)
    predicted_class = int(prediction[0])
    return {"species": species_names[predicted_class]}