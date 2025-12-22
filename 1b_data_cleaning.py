import pandas as pd

# Define the input and output file names
input_filename = 'water_potability.csv'
output_filename = 'cleaned_water_data.csv'

# 1. Load the real-world dataset
try:
    df = pd.read_csv(input_filename)
    print(f"Successfully loaded '{input_filename}'")
except FileNotFoundError:
    print(f"Error: The file '{input_filename}' was not found.")
    print("Please make sure you have downloaded it from Kaggle and placed it in the project folder.")
    exit()

# 2. Explore the data
print("\n--- Data Information ---")
df.info()

# Check for missing values - this will show us which columns have problems
print("\n--- Missing Values Before Cleaning ---")
print(df.isnull().sum())

# 3. Clean the data
# We will fill the missing values (NaN) with the mean of their respective columns.
# This is a common and effective strategy for handling missing numerical data.
df['ph'].fillna(df['ph'].mean(), inplace=True)
df['Sulfate'].fillna(df['Sulfate'].mean(), inplace=True)
df['Trihalomethanes'].fillna(df['Trihalomethanes'].mean(), inplace=True)

print("\n--- Missing Values After Cleaning ---")
print(df.isnull().sum())
print("\nData has been cleaned successfully.")

# 4. Save the cleaned data to a new CSV file
df.to_csv(output_filename, index=False)
print(f"\nCleaned data saved to '{output_filename}'.")
print("You can now use this file for training your model.")

