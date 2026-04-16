import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from pathlib import Path

# Absolute path to your models folder
MODEL_FOLDER = Path(r"C:\Users\H\Desktop\next_word_prediction_project\models")

# Load tokenizer
with open(MODEL_FOLDER / "token.pkl", "rb") as f:
    tokenizer = pickle.load(f)

# Load Keras model
model = load_model(MODEL_FOLDER / "nextword_model.h5")

# Define max sequence length (same as used during training)
MAX_SEQUENCE_LEN = 10  # adjust according to your training

def predict_next_word(text: str) -> str:
    """
    Predict the next word for a given input text.
    """
    if not text:
        return ""

    # Convert text to sequence
    sequence = tokenizer.texts_to_sequences([text])[0]

    if not sequence:
        return ""  # word not in tokenizer

    # Pad sequence
    padded = pad_sequences([sequence], maxlen=MAX_SEQUENCE_LEN-1, padding='pre')

    # Predict next word index
    pred_index = model.predict(padded, verbose=0).argmax(axis=-1)[0]

    # Convert index to word
    for word, index in tokenizer.word_index.items():
        if index == pred_index:
            return word

    return ""
