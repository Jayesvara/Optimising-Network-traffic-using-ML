import numpy as np
from sklearn.metrics import mean_absolute_error

# Example: actual and predicted packet lengths
# Replace these with your real arrays
actual = np.array([100, 150, 120, 130, 110])
predicted = np.array([102, 148, 118, 135, 108])

# Method 1: Using sklearn
mae = mean_absolute_error(actual, predicted)
print("Mean Absolute Error (MAE):", mae)

# Method 2: Using pure numpy
mae_np = np.mean(np.abs(actual - predicted))
print("Mean Absolute Error using numpy:", mae_np)
