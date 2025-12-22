import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# 1. Load the CLEANED Dataset
try:
    df = pd.read_csv('cleaned_water_data.csv')
    print("Cleaned dataset loaded successfully.")
except FileNotFoundError:
    print("Error: 'cleaned_water_data.csv' not found.")
    print("Please run '1b_data_cleaning.py' first to create the cleaned dataset.")
    exit()

# 2. Prepare the Data
# Define features (X) and target (y) based on the new dataset
features = [
    'ph', 'Hardness', 'Solids', 'Chloramines', 'Sulfate',
    'Conductivity', 'Organic_carbon', 'Trihalomethanes', 'Turbidity'
]
target = 'Potability' # 0 means Not Potable, 1 means Potable

X = df[features]
y = df[target]

# 3. Split Data into Training and Testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"Data split into {len(X_train)} training samples and {len(X_test)} testing samples.")

# 4. Choose and Train the Model
print("\nTraining the RandomForestClassifier model on the new dataset...")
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
print(confusion_matrix(y_test, y_pred))
print("------------------------")

# 6. Save the Trained Model with a new name
model_filename = 'water_quality_model.joblib'
joblib.dump(model, model_filename)
print(f"\nTrained model saved as '{model_filename}'")

