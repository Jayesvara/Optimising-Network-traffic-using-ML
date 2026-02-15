import tkinter as tk
from tkinter import filedialog
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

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
# Run Reactive Hybrid SDN
# ---------------------------
def run_hybrid_sdn():
    global metrics

    if df is None:
        log.insert(tk.END, "Load CSV first!\n")
        return

    time = df['Time'].values
    length = df['Length'].values

    # ---------------------------
    # Congestion Detection
    # ---------------------------
    threshold = np.mean(length) * 1.2  # reactive threshold
    congestion_events = np.sum(length > threshold)

    # Reactive switching (after congestion)
    routing_switches = congestion_events

    # ---------------------------
    # Latency (proxy)
    # ---------------------------
    inter_arrival = np.diff(time)
    avg_latency = np.mean(inter_arrival) if len(inter_arrival) > 0 else 0

    # ---------------------------
    # Packet Loss Estimation (REALISTIC)
    # ---------------------------
    # Severe congestion, no QoS, no prediction
    drop_probability = 0.6   # 60% of congested packets dropped

    packet_loss_percent = (congestion_events * drop_probability / len(length)) * 100

    metrics = {
        "Packets": len(length),
        "Threshold": threshold,
        "Congestion": congestion_events,
        "Switches": routing_switches,
        "Latency": avg_latency,
        "Loss": packet_loss_percent
    }

    log.insert(tk.END, "\n--- Reactive Hybrid SDN Executed ---\n")
    log.insert(tk.END, f"Congestion Events : {congestion_events}\n")
    log.insert(tk.END, f"Routing Switches  : {routing_switches}\n")

    plot_traffic(time, length, threshold)

    status.config(text="Status: Reactive SDN Completed")

# ---------------------------
# Plot traffic
# ---------------------------
def plot_traffic(time, length, threshold):
    fig, ax = plt.subplots(figsize=(6,4))

    ax.plot(time, length, label="Actual Traffic")
    ax.axhline(y=threshold, color='red', linestyle='--', label="Congestion Threshold")

    congested_idx = np.where(length > threshold)
    ax.scatter(time[congested_idx], length[congested_idx], color='red', s=10)

    ax.set_title("Baseline Hybrid SDN (Reactive Routing)")
    ax.set_xlabel("Time (s)")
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
        log.insert(tk.END, "Run Hybrid SDN first!\n")
        return

    log.insert(tk.END, "\n--- Performance Metrics (Baseline) ---\n")
    log.insert(tk.END, f"Total Packets        : {metrics['Packets']}\n")
    log.insert(tk.END, f"Congestion Events    : {metrics['Congestion']}\n")
    log.insert(tk.END, f"Routing Switches     : {metrics['Switches']}\n")
    log.insert(tk.END, f"Avg Latency (proxy)  : {metrics['Latency']:.6f} s\n")
    log.insert(tk.END, f"Estimated Packet Loss: {metrics['Loss']:.2f} %\n")

# ---------------------------
# GUI Layout
# ---------------------------
root = tk.Tk()
root.title("Baseline Hybrid SDN – Reactive Routing")
root.geometry("760x720")

tk.Button(root, text="Load Wireshark CSV", command=load_csv).pack(pady=5)
tk.Button(root, text="Run Hybrid SDN", command=run_hybrid_sdn).pack(pady=5)
tk.Button(root, text="Show Metrics", command=show_metrics).pack(pady=5)

status = tk.Label(root, text="Status: Waiting for CSV", fg="blue")
status.pack(pady=5)

log = tk.Text(root, height=14)
log.pack(pady=10)

root.mainloop()
