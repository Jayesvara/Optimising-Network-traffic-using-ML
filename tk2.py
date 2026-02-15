'''idhu 2nd time use pana code but now skeptical'''
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import messagebox, scrolledtext

# ---------------------------
# Prediction + Routing Logic
# ---------------------------
def run_prediction():
    try:
        csv_path = r"C:\Users\anaba\OneDrive\Desktop\rev\sample2.csv"
        df = pd.read_csv(csv_path)

        data = df['Length'].values

        seq_len = 5
        X, y = [], []

        for i in range(len(data) - seq_len):
            X.append(data[i:i + seq_len])
            y.append(data[i + seq_len])

        X, y = np.array(X), np.array(y)

        model = LinearRegression()
        model.fit(X, y)

        future_packets = 5
        window = list(data[-seq_len:])
        predictions = []

        threshold = np.mean(data) * 1.2

        output_text.delete(1.0, tk.END)
        output_text.insert(tk.END, "Hybrid SDN Routing Decisions\n")
        output_text.insert(tk.END, "-"*40 + "\n")

        for i in range(future_packets):
            pred = model.predict(np.array(window).reshape(1, -1))[0]
            predictions.append(pred)

            if pred > threshold:
                decision = "Switch Path"
            else:
                decision = "Keep Default"

            output_text.insert(
                tk.END,
                f"Predicted Packet {i+1}: {pred:.2f} bytes | Routing: {decision}\n"
            )

            window.pop(0)
            window.append(pred)

        # Plot
        plt.figure(figsize=(10,5))
        plt.plot(range(len(data)), data, label="Actual Packet Lengths")
        plt.plot(range(len(data), len(data)+future_packets),
                 predictions, 'r--', label="Predicted Packets")
        plt.axhline(y=threshold, color='orange', linestyle=':',
                    label="Congestion Threshold")
        plt.xlabel("Packet Index")
        plt.ylabel("Packet Length (bytes)")
        plt.title("Hybrid SDN Traffic Prediction – Sample 2")
        plt.legend()
        plt.grid(True)
        plt.show()

    except Exception as e:
        messagebox.showerror("Error", str(e))


# ---------------------------
# GUI Layout
# ---------------------------
root = tk.Tk()
root.title("Hybrid SDN Traffic Optimization System")
root.geometry("600x400")

title = tk.Label(
    root,
    text="Hybrid SDN Traffic Prediction Dashboard",
    font=("Arial", 14, "bold")
)
title.pack(pady=10)

run_button = tk.Button(
    root,
    text="Run Traffic Prediction",
    font=("Arial", 12),
    bg="lightblue",
    command=run_prediction
)
run_button.pack(pady=10)

output_text = scrolledtext.ScrolledText(
    root,
    width=70,
    height=15,
    font=("Consolas", 10)
)
output_text.pack(pady=10)

root.mainloop()



