import pandas as pd
import numpy as np

# Set a seed for reproducibility
np.random.seed(42)

# Define the number of data points
num_samples = 2000

# Generate data for each feature
# We create logical relationships between features to make the data realistic.
# For example, high temperature and low rainfall should lead to a 'Dry' status.

# Rainfall (lower values are more common)
rainfall = np.random.exponential(scale=50, size=num_samples)

# Temperature (normal distribution around a mean)
temperature = np.random.normal(loc=25, scale=8, size=num_samples)

# Evaporation (tends to be higher when temperature is high)
evaporation = temperature * 2 + np.random.normal(0, 10, size=num_samples)
evaporation = np.clip(evaporation, 0, None) # Evaporation cannot be negative

# Outflow (water usage)
outflow = np.random.uniform(500, 5000, size=num_samples)

# Month (to capture seasonality)
month = np.random.randint(1, 13, size=num_samples)

# Create the target variable 'Status' based on logical conditions
status = []
for i in range(num_samples):
    # Calculate a score based on conditions
    # High rainfall is good, high temp/evaporation/outflow is bad
    score = (rainfall[i] * 2) - (temperature[i] * 1.5) - (evaporation[i] * 1.5) - (outflow[i] / 100)

    # Add seasonal effect (e.g., summer months are tougher)
    if month[i] in [4, 5, 6, 7]:
        score -= 50

    if score > -100:
        status.append('Normal')
    elif -250 < score <= -100:
        status.append('Low')
    else:
        status.append('Dry')

# Create a DataFrame
df = pd.DataFrame({
    'Rainfall_mm': rainfall,
    'Temperature_C': temperature,
    'Evaporation_mm': evaporation,
    'Outflow_cusecs': outflow,
    'Month': month,
    'Status': status
})

# Save the DataFrame to a CSV file
file_path = 'water_body_data.csv'
df.to_csv(file_path, index=False)

print(f"Successfully generated dataset with {num_samples} samples.")
print(f"File saved as '{file_path}'")
print("\nFirst 5 rows of the dataset:")
print(df.head())
print("\nDistribution of Status:")
print(df['Status'].value_counts())
