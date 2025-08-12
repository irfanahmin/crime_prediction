#forecasting.py
import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler

def build_and_train_lstm(series: pd.Series, save_path: str):
    # scale
    scaler = MinMaxScaler()
    data = scaler.fit_transform(series.values.reshape(-1,1))
    # prepare sequences
    X, y = [], []
    seq_len = 10
    for i in range(len(data)-seq_len):
        X.append(data[i:i+seq_len])
        y.append(data[i+seq_len])
    X, y = np.array(X), np.array(y)
    # model
    model = Sequential([
        LSTM(50, input_shape=(seq_len,1)),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    model.fit(X, y, epochs=20, batch_size=16)
    model.save(save_path)
    return model, scaler