# Import pandas for data handling and analysis
import pandas as pd

# Import matplotlib for plotting CV curves
import matplotlib.pyplot as plt

# Import LinearRegression for baseline fitting
from sklearn.linear_model import LinearRegression

# Import NumPy for numerical operations
import numpy as np


# -------------------- Load and prepare data --------------------

# Read the Excel file containing CV data into a DataFrame
df = pd.read_excel("data/cv_data.xlsx")

# Rename columns for clarity and consistency
df.columns = ['Potential', 'Current']

# Reset index to ensure sequential indexing
df = df.reset_index(drop=True)


# -------------------- Identify forward scans --------------------

# Find index where scan direction changes (maximum potential)
cutoff_index = df['Potential'].idxmax()

# Extract forward scan (start to switching potential)
first_half = df.iloc[0:cutoff_index + 1].copy()

# -------------------- Define baseline fitting range --------------------

# Use first 20% of the forward scan for baseline fitting
baseline_fraction = 0.2

baseline_cutoff = first_half['Potential'].min() + baseline_fraction * (
    first_half['Potential'].max() - first_half['Potential'].min()
)

forward_baseline_region = first_half[
    first_half['Potential'] <= baseline_cutoff
]

# Reshape potential values into 2D array for regression
X1 = forward_baseline_region['Potential'].values.reshape(-1, 1)

# Extract current values for regression
y1 = forward_baseline_region['Current'].values

# Fit a linear regression model to the baseline fitting
model1 = LinearRegression().fit(X1, y1)

# Predict baseline current across the entire forward scan
baseline_pred_1 = model1.predict(
    first_half['Potential'].values.reshape(-1, 1)
)

# Subtract baseline from raw current to obtain corrected current
first_half['Corrected_Current'] = (
    first_half['Current'] - baseline_pred_1
)


# -------------------- Anodic peak extraction --------------------

# Search anodic peak after baseline fitting
anodic_region = first_half[
    first_half['Potential'] > baseline_cutoff
]

# Determine the maximum corrected current within the anodic region
anodic_peak_current = anodic_region['Corrected_Current'].max()

# Find the potential corresponding to the anodic peak current
anodic_peak_potential = anodic_region.loc[
    anodic_region['Corrected_Current'].idxmax(), 'Potential'
]


# -------------------- Output results --------------------

# Print a summary header
print("Data Summary")

# Print anodic peak current and corresponding potential
print(
    f"Anodic Peak: {anodic_peak_current:.4e} A "
    f"at {anodic_peak_potential:.3f} V"
)


# -------------------- Plotting --------------------

# Create a figure for the baseline-corrected forward scan
plt.figure("Forward Scan")

# Plot corrected current versus potential
plt.plot(
    first_half['Potential'],
    first_half['Corrected_Current'],
    label='Corrected Current'
)

# Add plot title
plt.title('Forward Scan – Baseline Corrected')

# Label x-axis
plt.xlabel('Potential (V)')

# Label y-axis
plt.ylabel('Current (A)')

# Display legend
plt.legend()

# Enable grid for better readability
plt.grid(True)


# Create a figure showing original CV with baseline
plt.figure("Original CV with Forward Baseline")

# Plot original CV data
plt.plot(
    df['Potential'],
    df['Current'],
    label='Original CV'
)

# Overlay the fitted forward-scan baseline
plt.plot(
    first_half['Potential'],
    baseline_pred_1,
    label='Forward Baseline',
    linestyle='--'
)

# Add plot title
plt.title('Original CV with Forward Baseline')

# Label axes
plt.xlabel('Potential (V)')
plt.ylabel('Current (A)')

# Show legend
plt.legend()

# Enable grid
plt.grid(True)

# Display all figures
plt.show()
