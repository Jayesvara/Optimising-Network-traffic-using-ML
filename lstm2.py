import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Load data
df = pd.read_csv("sample1.csv")

data = df["Length"].values

# Create time-window sequences
def create_sequences(data, window=10):
    X, y = [], []
    for i in range(len(data) - window):
        X.append(data[i:i+window])
        y.append(data[i+window])
    return np.array(X), np.array(y)

X, y = create_sequences(data, window=10)

# Train-test split
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
predicted = model.predict(X_test)

# Plot
plt.plot(y_test, label="Actual Traffic")
plt.plot(predicted, label="Predicted Traffic")
plt.legend()
plt.title("Traffic Prediction (LSTM-style Sequence Learning)")
plt.show()
