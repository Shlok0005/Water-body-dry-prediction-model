import pandas as pd

# --- Configuration ---
# ACTION REQUIRED: Please check the script output and update the names below
# to match the names printed from your files.
# --- FIX: Using a more flexible search and a valid city name ---
TARGET_RESERVOIR_KEYWORD = 'METTUR' 
TARGET_CITY = 'Chennai' # Changed from 'Kattankulathur' to a valid city from your file

# --- Filenames ---
reservoir_file = 'Daily_data_of_reservoir_level_of_Central_Water_Commission_(CWC)_Agency_during_March_2024.csv'
weather_file = 'india_2000_2024_daily_weather.csv'
output_file = 'merged_reservoir_weather_data.csv'

print("--- Starting Data Merging and Cleaning Process ---")

# --- 1. Load and Preprocess Reservoir Data ---
try:
    print(f"Loading reservoir data from '{reservoir_file}'...")
    reservoir_df = pd.read_csv(reservoir_file)
except FileNotFoundError:
    print(f"Error: Make sure '{reservoir_file}' is in your project folder.")
    exit()

# Standardizing column names
reservoir_df.columns = [col.strip().upper().replace(' ', '_') for col in reservoir_df.columns]

DATE_COL = 'DATE'
RESERVOIR_COL = 'RESERVOIR_NAME'
LEVEL_COL = 'LEVEL'

# --- NEW DIAGNOSTIC: Show available reservoir names ---
if RESERVOIR_COL in reservoir_df.columns:
    available_reservoirs = reservoir_df[RESERVOIR_COL].unique()
    print(f"\nFound {len(available_reservoirs)} unique reservoir names.")
    print("A few examples:", available_reservoirs[:5]) # Print first 5 examples
else:
    print(f"Error: Column '{RESERVOIR_COL}' not found in reservoir file!")
    exit()
# ---

reservoir_df[DATE_COL] = pd.to_datetime(reservoir_df[DATE_COL])
# --- FIX: Using .str.contains() for a more flexible search ---
reservoir_df_filtered = reservoir_df[reservoir_df[RESERVOIR_COL].str.strip().str.upper().str.contains(TARGET_RESERVOIR_KEYWORD)]

print(f"\nFound {len(reservoir_df_filtered)} rows for target reservoir containing '{TARGET_RESERVOIR_KEYWORD}'.")
if not reservoir_df_filtered.empty:
    print(f"  - Reservoir data date range: {reservoir_df_filtered[DATE_COL].min().date()} to {reservoir_df_filtered[DATE_COL].max().date()}")
print("-" * 30)

reservoir_df_filtered = reservoir_df_filtered[[DATE_COL, LEVEL_COL]].rename(columns={DATE_COL: 'Date', LEVEL_COL: 'Water_Level_m'})
reservoir_df_filtered['Water_Level_m'] = reservoir_df_filtered['Water_Level_m'].ffill()
print("Reservoir data processed successfully.")


# --- 2. Load and Preprocess Weather Data ---
try:
    print(f"\nLoading weather data from '{weather_file}'...")
    weather_df = pd.read_csv(weather_file)
except FileNotFoundError:
    print(f"Error: Make sure '{weather_file}' is in your project folder.")
    exit()

weather_df.columns = [col.strip().lower().replace(' ', '_') for col in weather_df.columns]

# --- NEW DIAGNOSTIC: Show available city names ---
if 'city' in weather_df.columns:
    available_cities = weather_df['city'].unique()
    print(f"\nFound {len(available_cities)} unique city names.")
    print("A few examples:", available_cities[:5]) # Print first 5 examples
else:
    print("Error: Column 'city' not found in weather file!")
    exit()
# ---

weather_df_city = weather_df[weather_df['city'].str.strip() == TARGET_CITY].copy()
weather_df_city['date'] = pd.to_datetime(weather_df_city['date'])

print(f"\nFound {len(weather_df_city)} rows for target city '{TARGET_CITY}'.")
if not weather_df_city.empty:
    print(f"  - Weather data date range: {weather_df_city['date'].min().date()} to {weather_df_city['date'].max().date()}")
print("-" * 30)

weather_df_city = weather_df_city.rename(columns={'date': 'Date'})
print("Weather data processed successfully.")


# --- 3. Merge the Two Datasets ---
print("\nMerging reservoir and weather data...")
if reservoir_df_filtered.empty or weather_df_city.empty:
    print("\nError: One of the dataframes is empty. Cannot merge.")
    print("Please check the available names printed above and update the TARGET_RESERVOIR and TARGET_CITY variables in the script.")
    exit()

final_df = pd.merge(reservoir_df_filtered, weather_df_city, on='Date', how='inner')


# --- 4. Feature Engineering: Create the 'Status' Target Column ---
if final_df.empty:
    print("\nError: The merged dataframe is empty. No overlapping dates found.")
    exit()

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
model_ready_df = final_df[['Date', 'temperature_2m_max', 'precipitation_sum', 'wind_speed_10m_max', 'Water_Level_m', 'Status']]
model_ready_df = model_ready_df.rename(columns={
    'temperature_2m_max': 'Max_Temp_C',
    'precipitation_sum': 'Rainfall_mm',
    'wind_speed_10m_max': 'Max_Wind_Speed_kmh'
})

model_ready_df.to_csv(output_file, index=False)

print(f"\n--- Process Complete! ---")
print(f"Final merged and cleaned data saved to '{output_file}'")
print("\nFirst 5 rows of the final dataset:")
print(model_ready_df.head())

