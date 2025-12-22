import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report

# --- Configuration ---
MODEL_FILE = 'real_data_water_model.joblib'
DATA_FILE = 'merged_reservoir_weather_data.csv'
OUTPUT_GRAPH_FILE = 'prediction_comparison_graph.png'

print("--- Prediction Visualization Script ---")

# --- 1. Load the Model and Data ---
try:
    print(f"Loading model from '{MODEL_FILE}'...")
    model = joblib.load(MODEL_FILE)
except FileNotFoundError:
    print(f"Error: Model file '{MODEL_FILE}' not found. Please run the training script (2b) first.")
    exit()

try:
    print(f"Loading data from '{DATA_FILE}'...")
    df = pd.read_csv(DATA_FILE)
except FileNotFoundError:
    print(f"Error: Data file '{DATA_FILE}' not found. Please run the merging script (1c) first.")
    exit()

print("Model and data loaded successfully.")

# --- 2. Prepare Data for Prediction ---
# The features must be the same as used in training
features = ['Max_Temp_C', 'Rainfall_mm', 'Max_Wind_Speed_kmh']
target = 'Status'

# Check if required columns exist
if not all(feature in df.columns for feature in features):
    print(f"Error: The data file is missing one of the required feature columns: {features}")
    exit()
if target not in df.columns:
    print(f"Error: The data file is missing the target column: '{target}'")
    exit()

X_data = df[features]
y_actual = df[target]

# --- 3. Make Predictions on the Entire Dataset ---
print("Making predictions on the dataset...")
y_predicted = model.predict(X_data)

# --- 4. Print a Detailed Performance Report ---
# This gives precision, recall, and F1-score for each category
print("\n--- Model Performance Report ---")
# Define the order of labels for a consistent report
labels_order = ['Normal', 'Low', 'Dry']
print(classification_report(y_actual, y_predicted, labels=labels_order, zero_division=0))
print("-" * 30)


# --- 5. Generate and Save the Comparison Graph ---
print("Generating comparison graph...")

# Create a DataFrame to hold the counts of actual vs. predicted values
actual_counts = y_actual.value_counts()
predicted_counts = pd.Series(y_predicted, name='Status').value_counts()

# Combine into a single DataFrame for easy plotting
comparison_df = pd.DataFrame({
    'Actual Counts': actual_counts,
    'Predicted Counts': predicted_counts
}).fillna(0).astype(int).reindex(labels_order) # Use reindex to ensure consistent order

# Plotting the data
plt.style.use('seaborn-v0_8-whitegrid')
fig, ax = plt.subplots(figsize=(10, 6))

comparison_df.plot(kind='bar', ax=ax, width=0.8)

# Formatting the plot for clarity
ax.set_title('Comparison of Actual vs. Predicted Reservoir Status', fontsize=16)
ax.set_xlabel('Reservoir Status Category', fontsize=12)
ax.set_ylabel('Number of Days', fontsize=12)
ax.tick_params(axis='x', rotation=0) # Keep x-axis labels horizontal
ax.legend(title='Count Type')
ax.grid(axis='y', linestyle='--', alpha=0.7)

# Add text labels on top of each bar
for container in ax.containers:
    ax.bar_label(container, label_type='edge', fontsize=10, padding=3)

plt.tight_layout()

# Save the plot to a file
plt.savefig(OUTPUT_GRAPH_FILE)
print(f"\nGraph saved successfully as '{OUTPUT_GRAPH_FILE}'")

# Optionally, display the plot if you are running this in an interactive environment
# plt.show()
