import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# 1. Load the Merged and Cleaned Dataset
try:
    df = pd.read_csv('merged_reservoir_weather_data.csv')
    print("Merged dataset loaded successfully.")
except FileNotFoundError:
    print("Error: 'merged_reservoir_weather_data.csv' not found.")
    print("Please run '1c_merge_real_data.py' first to create the dataset.")
    exit()

# Handle any potential remaining missing values
df.dropna(inplace=True)

# 2. Prepare the Data
# Define features (X) and target (y)
features = ['Max_Temp_C', 'Rainfall_mm', 'Max_Wind_Speed_kmh']
target = 'Status'

X = df[features]
y = df[target]

# 3. Split Data into Training and Testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"Data split into {len(X_train)} training samples and {len(X_test)} testing samples.")

# 4. Choose and Train the Model
print("\nTraining the RandomForestClassifier model on real-world data...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
print("Model training complete.")

# 5. Evaluate the Model
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\n--- Model Evaluation ---")
print(f"Model Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred, labels=['Normal', 'Low', 'Dry']))
print("------------------------")

# 6. Save the Trained Model
model_filename = 'real_data_water_model.joblib'
joblib.dump(model, model_filename)
print(f"\nTrained model saved as '{model_filename}'")
