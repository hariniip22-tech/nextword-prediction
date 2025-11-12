import pandas as pd
import numpy as np
from tensorflow.keras.models import Sequential # type: ignore
from tensorflow.keras.layers import Embedding, LSTM, Dense, Bidirectional # type: ignore
from tensorflow.keras.preprocessing.text import Tokenizer # type: ignore
from tensorflow.keras.preprocessing.sequence import pad_sequences # type: ignore
from tensorflow.keras.optimizers import Adam # type: ignore
import pickle
import tensorflow as tf

# Load dataset
data_path = "datasets/medium_data.csv"
medium_data = pd.read_csv(data_path)
print(f"Number of records: {medium_data.shape[0]}, Number of fields: {medium_data.shape[1]}")

# Clean dataset
medium_data['title'] = medium_data['title'].apply(lambda x: x.replace(u'\xa0', u' '))
medium_data['title'] = medium_data['title'].apply(lambda x: x.replace('\u200a', ' '))

# Tokenize text
tokenizer = Tokenizer(oov_token='<oov>')  # Tokenizer with out-of-vocabulary token
tokenizer.fit_on_texts(medium_data['title'])
total_words = len(tokenizer.word_index) + 1
print(f"Total number of words: {total_words}")

# Create input sequences
input_sequences = []
for line in medium_data['title']:
    token_list = tokenizer.texts_to_sequences([line])[0]
    for i in range(1, len(token_list)):
        n_gram_sequence = token_list[:i + 1]
        input_sequences.append(n_gram_sequence)

print(f"Total input sequences: {len(input_sequences)}")

# Pad sequences
max_sequence_len = max([len(x) for x in input_sequences])
input_sequences = np.array(pad_sequences(input_sequences, maxlen=max_sequence_len, padding='pre'))
xs, labels = input_sequences[:, :-1], input_sequences[:, -1]
ys = tf.keras.utils.to_categorical(labels, num_classes=total_words)

# Build model
model = Sequential([
    Embedding(total_words, 100, input_length=max_sequence_len - 1),
    Bidirectional(LSTM(150)),
    Dense(total_words, activation='softmax')
])
adam = Adam(learning_rate=0.01)
model.compile(loss='categorical_crossentropy', optimizer=adam, metrics=['accuracy'])

# Train model
history = model.fit(xs, ys, epochs=40, verbose=1)

# Save model and tokenizer
with open('models/train1.pkl', 'wb') as f:
    pickle.dump(model.to_json(), f)
print("model arcgitecture saved")

model.save_weights('models/train1_weights.weights.h5')
print("model weightssaved")

with open('models/train1_tokenizer.pkl', 'wb') as f1:
    pickle.dump(tokenizer, f1)
print("toke saved")

print("Model training complete. Files saved to the models/ directory.")
