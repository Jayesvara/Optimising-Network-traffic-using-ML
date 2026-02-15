import pandas as pd

# Full path to your CSV file
csv_path = r"C:\Users\anaba\OneDrive\Desktop\rev\sample1.csv"

# Read CSV
df = pd.read_csv(csv_path)

# Show first 5 rows
print(df.head())
'''We captured real network traffic from our Wi-Fi interface using Wireshark.”

“This Python script reads the captured CSV and structures it for analysis.”

“Here, you can see columns like No., Time, Source, Destination, Protocol, Length, and Info.”

“We can now perform analytics on packet size, protocols, and traffic patterns to detect congestion point'''