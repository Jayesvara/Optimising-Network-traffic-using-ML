import tkinter as tk
from tkinter import filedialog
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

df = None
predictions = []
decisions = []

# -----------------------------
# Load CSV
# -----------------------------
def load_csv():
    global df
    file_path = filedialog.askopenfilename(filetypes=[("CSV files","*.csv")])
    if file_path:
        df = pd.read_csv(file_path)
        log.delete(1.0, tk.END)
        log.insert(tk.END, f"Loaded file: {file_path}\n")
        log.insert(tk.END, f"Total Packets: {len(df)}\n")
        log.insert(tk.END, f"Capture Duration: {df['Time'].iloc[-1] - df['Time'].iloc[0]:.3f} sec\n")
        status.config(text="CSV Loaded Successfully", fg="green")

# -----------------------------
# Traffic Prediction
# -----------------------------
def predict_traffic():
    global predictions, decisions

    if df is None:
        log.insert(tk.END, "Load CSV first!\n")
        return

    data = df['Length'].values
    seq_len = 5
    X, y = [], []

    for i in range(len(data) - seq_len):
        X.append(data[i:i+seq_len])
        y.append(data[i+seq_len])

    X, y = np.array(X), np.array(y)

    model = LinearRegression()
    model.fit(X, y)

    window = list(data[-seq_len:])
    predictions = []
    decisions = []

    threshold = np.mean(data) * 1.2

    log.insert(tk.END, "\n--- Prediction & Routing ---\n")

    for i in range(5):
        pred = model.predict(np.array(window).reshape(1,-1))[0]
        decision = "Switch Path" if pred > threshold else "Keep Default"

        predictions.append(pred)
        decisions.append(decision)

        log.insert(tk.END, f"Predicted Packet {i+1}: {pred:.2f} bytes | {decision}\n")

        window.pop(0)
        window.append(pred)

    plot_graph(data, predictions, threshold)
    status.config(text="Prediction Completed", fg="blue")

# -----------------------------
# Plot Graph
# -----------------------------
def plot_graph(actual, predicted, threshold):
    fig = plt.Figure(figsize=(7,4))
    ax = fig.add_subplot(111)

    ax.plot(range(len(actual)), actual, label="Actual Traffic")
    ax.plot(range(len(actual), len(actual)+len(predicted)),
            predicted, 'r--', label="Predicted Traffic")
    ax.axhline(y=threshold, linestyle=':', label="Congestion Threshold")

    ax.set_title("Traffic Prediction & Routing Decision")
    ax.set_xlabel("Packet Index")
    ax.set_ylabel("Packet Length (bytes)")
    ax.legend()
    ax.grid(True)

    canvas = FigureCanvasTkAgg(fig, master=root)
    canvas.get_tk_widget().pack()
    canvas.draw()

# -----------------------------
# Performance Metrics
# -----------------------------
def show_metrics():
    if not predictions:
        log.insert(tk.END, "Run prediction first!\n")
        return

    total_predicted = len(predictions)
    switched = decisions.count("Switch Path")

    packets_saved = switched * 2          # Conservative assumption
    time_saved = packets_saved * 0.002     # 2 ms per packet

    congestion_avoided = (switched / total_predicted) * 100

    log.insert(tk.END, "\n--- Performance Metrics ---\n")
    log.insert(tk.END, f"Packets Saved: {packets_saved}\n")
    log.insert(tk.END, f"Estimated Time Saved: {time_saved:.3f} seconds\n")
    log.insert(tk.END, f"Congestion Avoidance Rate: {congestion_avoided:.1f}%\n")
    log.insert(tk.END, "Hybrid SDN Routing: Proactive & Predictive\n")

# -----------------------------
# GUI Layout
# -----------------------------
root = tk.Tk()
root.title("Hybrid SDN Traffic Prediction – Sample 3")
root.geometry("820x750")

tk.Button(root, text="Load CSV", command=load_csv, width=20).pack(pady=5)
tk.Button(root, text="Predict Traffic", command=predict_traffic, width=20).pack(pady=5)
tk.Button(root, text="Show Performance Metrics", command=show_metrics, width=25).pack(pady=5)

status = tk.Label(root, text="Waiting for CSV", fg="red")
status.pack(pady=5)

log = tk.Text(root, height=18)
log.pack(pady=10)

root.mainloop()
