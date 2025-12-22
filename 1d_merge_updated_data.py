import pandas as pd

# --- Configuration ---
# We will focus on a specific state and reservoir to make the project manageable.
TARGET_STATE = 'TAMIL NADU'
TARGET_RESERVOIR = 'METTUR'

# --- UPDATE: Using your new filenames ---
reservoir_file = 'Daily_data_of_reservoir_level_of_Central_Water_Commission_(CWC)_Agency_during_March_2024.csv'
weather_file = 'india_2000_2024_daily_weather.csv'
output_file = 'merged_reservoir_weather_data.csv'

print("--- Starting Data Merging and Cleaning Process ---")

# --- 1. Load and Preprocess Reservoir Data ---
try:
    print(f"Loading reservoir data from '{reservoir_file}'...")
    # Note: CWC files can have different column names. We will adapt to common ones.
    reservoir_df = pd.read_csv(reservoir_file)
except FileNotFoundError:
    print(f"Error: Make sure '{reservoir_file}' is in your project folder.")
    exit()

# Standardizing column names (these might need adjustment based on the exact file)
# Let's assume the columns are 'Date', 'State', 'Reservoir Name', 'Level_m'
reservoir_df.columns = [col.strip().upper().replace(' ', '_') for col in reservoir_df.columns]

# --- IMPORTANT: Update these column names if they are different in your file ---
DATE_COL = 'DATE'
STATE_COL = 'STATE'
RESERVOIR_COL = 'RESERVOIR_NAME' # Example name, might be RESERVOIR
LEVEL_COL = 'LEVEL_M'
# ---

# Convert 'Date' column to datetime objects for proper merging
reservoir_df[DATE_COL] = pd.to_datetime(reservoir_df[DATE_COL])

# Filter data for our target state and reservoir
reservoir_df = reservoir_df[(reservoir_df[STATE_COL] == TARGET_STATE) & (reservoir_df[RESERVOIR_COL] == TARGET_RESERVOIR)]

# Select and rename columns for clarity
reservoir_df = reservoir_df[[DATE_COL, LEVEL_COL]].rename(columns={DATE_COL: 'Date', LEVEL_COL: 'Water_Level_m'})

# Handle missing values by filling them with the previous day's value
reservoir_df['Water_Level_m'].fillna(method='ffill', inplace=True)
print("Reservoir data processed successfully.")


# --- 2. Load and Preprocess Weather Data ---
try:
    print(f"Loading weather data from '{weather_file}'...")
    weather_df = pd.read_csv(weather_file)
except FileNotFoundError:
    print(f"Error: Make sure '{weather_file}' is in your project folder.")
    exit()

# Standardizing weather column names
weather_df.columns = [col.strip().lower().replace(' ', '_') for col in weather_df.columns]

# Assuming weather file has 'date', 'city', 'temperature_max', 'precipitation', 'wind_speed_max'
# We will use 'Kattankulathur' as our city since it's the specified location.
TARGET_CITY = 'Kattankulathur'
weather_df_city = weather_df[weather_df['city'] == TARGET_CITY].copy()

# Convert 'date' to datetime objects
weather_df_city['date'] = pd.to_datetime(weather_df_city['date'])
weather_df_city = weather_df_city.rename(columns={'date': 'Date'})
print("Weather data processed successfully.")


# --- 3. Merge the Two Datasets ---
print("Merging reservoir and weather data...")
# We merge based on the 'Date' column
final_df = pd.merge(reservoir_df, weather_df_city, on='Date', how='inner')


# --- 4. Feature Engineering: Create the 'Status' Target Column ---
low_threshold = final_df['Water_Level_m'].quantile(0.25)
normal_threshold = final_df['Water_Level_m'].quantile(0.50)

def assign_status(level):
    if level <= low_threshold:
        return 'Dry'
    elif low_threshold < level <= normal_threshold:
        return 'Low'
    else:
        return 'Normal'

final_df['Status'] = final_df['Water_Level_m'].apply(assign_status)
print("Created 'Status' column based on water levels.")


# --- 5. Save the Final Dataset ---
# Assuming these column names exist after standardization
model_ready_df = final_df[['Date', 'temperature_max', 'precipitation', 'wind_speed_max', 'Water_Level_m', 'Status']]
model_ready_df = model_ready_df.rename(columns={
    'temperature_max': 'Max_Temp_C',
    'precipitation': 'Rainfall_mm',
    'wind_speed_max': 'Max_Wind_Speed_kmh'
})

model_ready_df.to_csv(output_file, index=False)

print(f"\n--- Process Complete! ---")
print(f"Final merged and cleaned data saved to '{output_file}'")
print("\nFirst 5 rows of the final dataset:")
print(model_ready_df.head())
