import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import matplotlib.pyplot as plt

# ---------------------------
# 1. Load and preprocess CSV
# ---------------------------
df = pd.read_csv(r"C:\Users\anaba\OneDrive\Desktop\rev\sample1.csv")

# Use 'Length' column as feature
data = df['Length'].values.reshape(-1, 1)

# Scale between 0 and 1
scaler = MinMaxScaler()
data_scaled = scaler.fit_transform(data)

# ---------------------------
# 2. Create sequences
# ---------------------------
def create_sequences(data, seq_length=10):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i+seq_length])
        y.append(data[i+seq_length])
    return np.array(X), np.array(y)

seq_length = 10
X, y = create_sequences(data_scaled, seq_length)

print("Input shape:", X.shape)
print("Output shape:", y.shape)

# ---------------------------
# 3. Build LSTM model
# ---------------------------
model = Sequential()
model.add(LSTM(50, activation='relu', input_shape=(seq_length, 1)))
model.add(Dense(1))
model.compile(optimizer='adam', loss='mse')

# ---------------------------
# 4. Train the model
# ---------------------------
history = model.fit(X, y, epochs=50, batch_size=16, verbose=1)

# ---------------------------
# 5. Make predictions
# ---------------------------
y_pred = model.predict(X)

# Inverse transform to original scale
y_pred_rescaled = scaler.inverse_transform(y_pred)
y_actual_rescaled = scaler.inverse_transform(y)

# ---------------------------
# 6. Plot results
# ---------------------------
plt.figure(figsize=(12,6))
plt.plot(y_actual_rescaled, label='Actual Length')
plt.plot(y_pred_rescaled, label='Predicted Length')
plt.title("LSTM Packet Length Prediction")
plt.xlabel("Time Step")
plt.ylabel("Packet Length")
plt.legend()
plt.show()
