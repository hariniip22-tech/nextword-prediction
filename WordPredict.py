import pickle
from tensorflow.keras.models import model_from_json # type: ignore
from tensorflow.keras.preprocessing.text import Tokenizer # type: ignore
from tensorflow.keras.preprocessing.sequence import pad_sequences # type: ignore
import numpy as np

# Load model and tokenizer
with open('models/train1.pkl', 'rb') as f:
    model_architecture = pickle.load(f)
model = model_from_json(model_architecture)

with open('models/train1_tokenizer.pkl', 'rb') as f:
    tokenizer = pickle.load(f)

model.load_weights('models/train1_weights.weights.h5')

# Define prediction function
def generate_next_words(seed_text, next_words):
    max_sequence_len = 40
    for _ in range(next_words):
        token_list = tokenizer.texts_to_sequences([seed_text])[0]
        token_list = pad_sequences([token_list], maxlen=max_sequence_len - 1, padding='pre')
        predicted = np.argmax(model.predict(token_list), axis=-1)
        output_word = ""
        for word, index in tokenizer.word_index.items():
            if index == predicted:
                output_word = word
                break
        seed_text += " " + output_word
    return seed_text
