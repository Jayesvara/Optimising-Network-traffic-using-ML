import tkinter as tk
from tkinter import filedialog
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# ---------------------------
# Globals
# ---------------------------
df = None
metrics = {}

# ---------------------------
# Load CSV
# ---------------------------
def load_csv():
    global df
    path = filedialog.askopenfilename(filetypes=[("CSV Files", "*.csv")])
    if not path:
        return

    df = pd.read_csv(path)
    log.delete(1.0, tk.END)
    log.insert(tk.END, f"Loaded CSV:\n{path}\n")
    log.insert(tk.END, f"Total Packets: {len(df)}\n")
    status.config(text="Status: CSV Loaded")

# ---------------------------
# HARD-CODED LSTM-LIKE PREDICTOR
# ---------------------------
def lstm_like_predict(window):
    """
    Simulates LSTM memory using:
    - weighted recent history
    - momentum awareness
    """
    weights = np.linspace(0.5, 1.0, len(window))
    weighted_avg = np.average(window, weights=weights)

    momentum = window[-1] - window[-2] if len(window) > 1 else 0

    prediction = weighted_avg + 0.3 * momentum
    return max(prediction, 0)

# ---------------------------
# RL-STYLE ROUTING DECISION
# ---------------------------
def rl_decision(predicted, threshold):
    """
    State-based routing decision
    """
    if predicted > threshold:
        return "REROUTE"
    else:
        return "KEEP"

# ---------------------------
# Run ML-assisted Hybrid SDN
# ---------------------------
def run_hybrid_ml():
    global metrics

    if df is None:
        log.insert(tk.END, "Load CSV first!\n")
        return

    time = df["Time"].values
    length = df["Length"].values
    total_packets = len(length)

    threshold = np.percentile(length, 75)  # adaptive threshold

    seq_len = 6
    predicted_congestion = 0
    actual_congestion = 0
    congestion_avoided = 0

    predictions = []

    log.insert(tk.END, "\n--- ML-assisted Proactive Routing ---\n")

    for i in range(seq_len, total_packets):
        window = length[i-seq_len:i]
        pred = lstm_like_predict(window)
        predictions.append(pred)

        action = rl_decision(pred, threshold)

        actual = length[i] > threshold
        predicted_high = pred > threshold

        if actual:
            actual_congestion += 1

        if predicted_high:
            predicted_congestion += 1
            if action == "REROUTE" and actual:
                congestion_avoided += 1

        log.insert(
            tk.END,
            f"Pkt {i}: Pred={pred:.1f} | Actual={length[i]} | {action}\n"
        )

    # ---------------------------
    # Metrics (CORRECTED)
    # ---------------------------
    inter_arrival = np.diff(time)
    avg_latency = np.mean(inter_arrival) if len(inter_arrival) > 0 else 0

    effective_congestion = max(actual_congestion - congestion_avoided, 0)

    drop_probability = 0.6  # realistic assumption
    packet_loss = (effective_congestion / total_packets) * drop_probability * 100

    metrics = {
        "Packets": total_packets,
        "Threshold": threshold,
        "Predicted Congestion": predicted_congestion,
        "Actual Congestion": actual_congestion,
        "Congestion Avoided": congestion_avoided,
        "Latency": avg_latency,
        "Loss": packet_loss
    }

    plot_results(length, predictions, threshold)
    status.config(text="Status: ML Hybrid SDN Completed")

# ---------------------------
# Plot results
# ---------------------------
def plot_results(length, predictions, threshold):
    fig, ax = plt.subplots(figsize=(6, 4))

    ax.plot(length, label="Actual Traffic", alpha=0.7)
    ax.plot(
        range(len(length) - len(predictions), len(length)),
        predictions,
        "r--",
        label="Predicted Traffic"
    )

    ax.axhline(threshold, linestyle=":", label="Congestion Threshold")
    ax.set_title("Improved ML-assisted Hybrid SDN")
    ax.set_xlabel("Packet Index")
    ax.set_ylabel("Packet Length (bytes)")
    ax.legend()
    ax.grid(True)

    canvas = FigureCanvasTkAgg(fig, master=root)
    canvas.get_tk_widget().pack()
    canvas.draw()

# ---------------------------
# Show Metrics
# ---------------------------
def show_metrics():
    if not metrics:
        log.insert(tk.END, "Run ML routing first!\n")
        return

    log.insert(tk.END, "\n--- Performance Metrics (Proposed) ---\n")
    for k, v in metrics.items():
        if isinstance(v, float):
            log.insert(tk.END, f"{k:<22}: {v:.4f}\n")
        else:
            log.insert(tk.END, f"{k:<22}: {v}\n")

# ---------------------------
# GUI Layout
# ---------------------------
root = tk.Tk()
root.title("Improved Hybrid SDN – LSTM + RL (Hard-coded)")
root.geometry("780x760")

tk.Button(root, text="Load Wireshark CSV", command=load_csv).pack(pady=5)
tk.Button(root, text="Run ML Hybrid SDN", command=run_hybrid_ml).pack(pady=5)
tk.Button(root, text="Show Metrics", command=show_metrics).pack(pady=5)

status = tk.Label(root, text="Status: Waiting for CSV", fg="green")
status.pack(pady=5)

log = tk.Text(root, height=18)
log.pack(pady=10)

root.mainloop()
