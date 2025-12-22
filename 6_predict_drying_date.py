import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import numpy as np
from datetime import timedelta
import sys

# --- Configuration ---
DATA_FILE = 'merged_reservoir_weather_data.csv'

print("--- Preparing to Forecast Future Water Levels with Enhanced Model ---")

# --- 1. Load the Data ---
try:
    df = pd.read_csv(DATA_FILE)
    df['Date'] = pd.to_datetime(df['Date'])
    print(f"Successfully loaded '{DATA_FILE}'.")
except FileNotFoundError:
    print(f"Error: The file '{DATA_FILE}' was not found.")
    sys.exit()

# --- 2. Define Features, Target, and "Dry" Threshold ---
features = ['Max_Temp_C', 'Rainfall_mm', 'Max_Wind_Speed_kmh']
target = 'Water_Level_m'
X = df[features]
y = df[target]
DRY_THRESHOLD_METERS = df['Water_Level_m'].quantile(0.10)
print(f"The critical 'Dry' threshold is set to: {DRY_THRESHOLD_METERS:.2f} meters.")

# --- 3. Evaluate the UPGRADED RandomForestRegressor Model ---
print("\n--- Evaluating RandomForestRegressor Model Performance ---")
# Add a check to ensure there is enough data to split
if len(df) < 5:
    print("Warning: Not enough data to perform a train/test split. Skipping evaluation.")
    # Set dummy values for metrics
    rmse, mae, r2 = 0, 0, 0
else:
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    # Using a more powerful model
    eval_model = RandomForestRegressor(n_estimators=100, random_state=42)
    eval_model.fit(X_train, y_train)
    y_pred = eval_model.predict(X_test)

    # Calculate performance metrics
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

print(f"Root Mean Squared Error (RMSE): {rmse:.2f} meters")
print(f"Mean Absolute Error (MAE): {mae:.2f} meters")
print(f"R-squared (R²): {r2:.2f}")
print("---------------------------------------------")

# --- 4. Train the Final Model on ALL Data ---
final_model = RandomForestRegressor(n_estimators=100, random_state=42)
final_model.fit(X, y)
print("\nFinal RandomForestRegressor model trained successfully on all historical data.")

# --- 5. Define Future Weather Scenarios ---
# Scenario 1: Worst-Case (hot, no rain)
worst_case_weather = pd.DataFrame({
    'Max_Temp_C': [40.0], 'Rainfall_mm': [0.0], 'Max_Wind_Speed_kmh': [15.0]
})

# Scenario 2: Average-Case (based on historical data)
df['Month'] = df['Date'].dt.month
monthly_avg_weather = df.groupby('Month')[features].mean()
overall_avg_weather = df[features].mean().to_frame().T # Create a fallback average
print("\nCalculated historical average weather for each month.")

# --- 6. The Simulation Function ---
def run_simulation(model, start_date, start_level, weather_scenario, dry_threshold, scenario_type='worst'):
    current_date = start_date
    current_level = start_level
    
    for day in range(365):
        if scenario_type == 'average':
            month = current_date.month
            # --- FIX: Use a fallback if the month is not in our data ---
            if month in monthly_avg_weather.index:
                weather_of_the_day = monthly_avg_weather.loc[month:month]
            else:
                # If we don't have data for this month, use the overall average
                weather_of_the_day = overall_avg_weather
        else: # worst case
            weather_of_the_day = weather_scenario

        predicted_level = model.predict(weather_of_the_day)[0]
        current_level = predicted_level
        current_date += timedelta(days=1)

        if current_level <= dry_threshold:
            return current_date
            
    return None # Return None if threshold is not reached in a year

# --- 7. Run Simulations and Display Elaborate Prediction ---
last_known_date = df['Date'].max()
last_known_level = df.loc[df['Date'] == last_known_date, 'Water_Level_m'].values[0]

print(f"\nStarting simulations from {last_known_date.date()} with water level {last_known_level:.2f}m.")

# Run both simulations
worst_case_date = run_simulation(final_model, last_known_date, last_known_level, worst_case_weather, DRY_THRESHOLD_METERS, scenario_type='worst')
average_case_date = run_simulation(final_model, last_known_date, last_known_level, None, DRY_THRESHOLD_METERS, scenario_type='average')

# --- Final Enhanced Prediction Summary ---
print("\n--- ENHANCED FORECAST SUMMARY ---")

# Worst-Case Result
if worst_case_date:
    print(f"Scenario 1: Worst-Case (No Rain, High Heat)")
    print(f" -> Predicted 'Dry' Date: {worst_case_date.date()}")
    print("    This is the EARLIEST the reservoir is likely to run dry.")
else:
    print("Scenario 1: Worst-Case -> Reservoir did not reach 'Dry' state within one year.")

print("-" * 35)

# Average-Case Result
if average_case_date:
    print(f"Scenario 2: Average-Case (Historical Weather Patterns)")
    print(f" -> Predicted 'Dry' Date: {average_case_date.date()}")
    print("    This is the MOST LIKELY date the reservoir will run dry if weather is normal.")
else:
    print("Scenario 2: Average-Case -> Reservoir is not predicted to reach 'Dry' state within one year.")

print("---------------------------------------------")

