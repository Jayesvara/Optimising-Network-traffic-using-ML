import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(r"C:\Users\anaba\OneDrive\Desktop\rev\sample1.csv")
plt.plot(df['Time'], df['Length'])
plt.xlabel('Time (s)')
plt.ylabel('Packet Length')
plt.title('WiFi Traffic Over Time')
plt.show()
