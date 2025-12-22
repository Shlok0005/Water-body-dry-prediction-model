# --- Code for 4b_generate_all_graphs.py ---
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sys

# --- Configuration ---
DATA_FILE = 'merged_reservoir_weather_data.csv'

print("--- Starting Graph Generation Process ---")

# --- 1. Load the Data ---
try:
    df = pd.read_csv(DATA_FILE)
    df['Date'] = pd.to_datetime(df['Date'])
    print(f"Successfully loaded '{DATA_FILE}'.")
except FileNotFoundError:
    print(f"Error: The file '{DATA_FILE}' was not found.")
    sys.exit()

# Set a professional style for the plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

# --- 2. Generate Graph 1: Bar Chart of Status Counts ---
print("Generating Bar Chart...")
plt.figure()
sns.countplot(data=df, x='Status', order=['Normal', 'Low', 'Dry'], palette=['#4caf50', '#ffc107', '#f44336'])
plt.title('Count of Days by Reservoir Status', fontsize=16)
plt.xlabel('Status', fontsize=12)
plt.ylabel('Number of Days', fontsize=12)
plt.savefig('bar_chart_status_counts.png')
print(" -> Saved 'bar_chart_status_counts.png'")

# --- 3. Generate Graph 2: The Pie Chart You Requested ---
print("Generating Pie Chart...")
status_counts = df['Status'].value_counts()
plt.figure()
plt.pie(status_counts, labels=status_counts.index, autopct='%1.1f%%', startangle=140, colors=['#4caf50', '#ffc107', '#f44336'])
plt.title('Distribution of Reservoir Status', fontsize=16)
plt.axis('equal')
plt.savefig('pie_chart_status_distribution.png')
print(" -> Saved 'pie_chart_status_distribution.png'")

print("\n--- All graphs have been generated successfully! ---")
