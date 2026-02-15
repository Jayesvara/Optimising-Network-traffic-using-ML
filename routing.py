import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# ---------------------------
# 1️⃣ Load CSV & prepare dapythta
# ---------------------------
csv_path = r"C:\Users\anaba\OneDrive\Desktop\rev\sample1.csv"
df = pd.read_csv(csv_path)

# Use 'Length' column as traffic feature
data = df['Length'].values

# Create sequences (last 5 packets to predict next)
seq_len = 5
X, y = [], []
for i in range(len(data) - seq_len):
    X.append(data[i:i + seq_len])
    y.append(data[i + seq_len])
X, y = np.array(X), np.array(y)

# ---------------------------
# 2️⃣ Train Linear Regression Model
# ---------------------------
model = LinearRegression()
model.fit(X, y)

# ---------------------------
# 3️⃣ Predict next packet(s)
# ---------------------------
# Predict the next 5 packets to simulate future traffic
num_future = 5
window = list(data[-seq_len:])
predicted_packets = []

for i in range(num_future):
    pred = model.predict(np.array(window).reshape(1, -1))[0]
    predicted_packets.append(pred)
    
    # ---------------------------
    # 4️⃣ Routing Decision Logic
    # ---------------------------
    # Define threshold for congestion (example: 120% of average traffic)
    threshold = np.mean(data) * 1.2
    if pred > threshold:
        decision = "Switch to Alternate Path"
    else:
        decision = "Keep Default Path"
    
    # Print console log
    print(f"Predicted Packet {i+1} Length: {pred:.2f} bytes | Routing Decision: {decision}")
    
    # Update window
    window.pop(0)
    window.append(pred)

# ---------------------------
# 5️⃣ Plot Actual vs Predicted
# ---------------------------
plt.figure(figsize=(12,6))
plt.plot(range(len(data)), data, label="Actual Packet Lengths")
plt.plot(range(len(data), len(data)+num_future), predicted_packets, 'r--', label="Predicted Future Packets")
plt.axhline(y=threshold, color='orange', linestyle=':', label="Congestion Threshold")
plt.xlabel("Packet Index")
plt.ylabel("Length (bytes)")
plt.title("Packet Prediction & Routing Decision Demo")
plt.legend()
plt.show()
