import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import numpy as np

# Load CSV
df = pd.read_csv(r"C:\Users\anaba\OneDrive\Desktop\rev\sample1.csv")

# Let's predict 'Length' of packets
data = df['Length'].values.reshape(-1, 1)

# Scale data between 0 and 1
scaler = MinMaxScaler()
data_scaled = scaler.fit_transform(data)

# Create sequences for LSTM
def create_sequences(data, seq_length=10):
    X, y = [], []
    for i in range(len(data)-seq_length):
        X.append(data[i:i+seq_length])
        y.append(data[i+seq_length])
    return np.array(X), np.array(y)

seq_length = 10
X, y = create_sequences(data_scaled, seq_length)

print(X.shape, y.shape)
