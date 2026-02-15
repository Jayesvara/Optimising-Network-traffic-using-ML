import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# 1️⃣ Load the CSV
csv_path = r"C:\Users\anaba\OneDrive\Desktop\rev\sample1.csv"
df = pd.read_csv(csv_path)

# 2️⃣ Prepare the data
data = df['Length'].values

# 3️⃣ Use last 5 packet lengths to predict next one
seq_len = 5
X, y = [], []
for i in range(len(data) - seq_len):
    X.append(data[i:i + seq_len])
    y.append(data[i + seq_len])
X, y = np.array(X), np.array(y)

# 4️⃣ Train Linear Regression model
model = LinearRegression()
model.fit(X, y)

# 5️⃣ Predict next packet length
pred = model.predict(X[-1].reshape(1, -1))
print("Predicted next packet length:", pred[0])

# 6️⃣ Plot actual vs predicted
plt.plot(range(len(data)), data, label="Actual Packet Lengths")
plt.axhline(y=pred[0], color='r', linestyle='--', label="Predicted Next Packet")
plt.xlabel("Packet Index")
plt.ylabel("Length")
plt.title("Packet Length Prediction Demo")
plt.legend()
plt.show()
