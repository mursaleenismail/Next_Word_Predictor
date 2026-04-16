from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from model_utils import predict_next_word

app = FastAPI(title="Next Word Prediction API")

# Input model
class TextInput(BaseModel):
    text: str

@app.get("/")
def read_root():
    return {"message": "Next Word Prediction API is running!"}

@app.post("/predict")
def predict_next(input_data: TextInput):
    text = input_data.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Input text cannot be empty.")

    next_word = predict_next_word(text)
    if not next_word:
        return {"next_word": None, "message": "No prediction available (word may be unknown)"}

    return {"next_word": next_word}
