import pandas as pd
from sklearn.linear_model import LinearRegression
import numpy as np

# Load your CSV first
df = pd.read_csv(r"C:\Users\anaba\OneDrive\Desktop\rev\sample1.csv")  # <- update path if needed

# Use last 5 packet lengths to predict next one
seq_len = 5
X, y = [], []
data = df['Length'].values
for i in range(len(data)-seq_len):
    X.append(data[i:i+seq_len])
    y.append(data[i+seq_len])
X, y = np.array(X), np.array(y)

# Train simple linear regression
model = LinearRegression()
model.fit(X, y)

# Predict next packet length
pred = model.predict(X[-1].reshape(1, -1))
print("Predicted next packet length:", pred[0])
