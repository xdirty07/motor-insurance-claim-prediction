#!/usr/bin/env python
# coding: utf-8

# In[1]:


# Import required libraries and load saved model and preprocessing objects.

import numpy as np
import pandas as pd
import joblib

# Load Decision Tree model
model = joblib.load(
    r"D:\insurance\data\processed\decision_tree_model.pkl"
)

# Load preprocessing objects
scaler = joblib.load(
    r"D:\insurance\data\processed\scaler.pkl"
)

encoder = joblib.load(
    r"D:\insurance\data\processed\encoder.pkl"
)

print("Decision Tree model loaded successfully!")
print("Scaler loaded successfully!")
print("Encoder loaded successfully!")


# In[2]:


# Create a sample insurance policy for claim prediction.

input_data = pd.DataFrame({
    "Exposure": [0.75],
    "VehPower": [6],
    "VehAge": [2],
    "DrivAge": [52],
    "BonusMalus": [50],
    "Density": [54],
    "Area": ["B"],
    "VehBrand": ["B12"],
    "VehGas": ["Diesel"],
    "Region": ["R22"]
})

display(input_data)


# In[4]:


# ============================================================
# MOTOR INSURANCE CLAIM PREDICTION - MODEL DEPLOYMENT
# ============================================================

import pandas as pd
import numpy as np
import joblib

# 1. Load saved model and preprocessing objects
model = joblib.load(
    r"D:\insurance\data\processed\decision_tree_model.pkl"
)

scaler = joblib.load(
    r"D:\insurance\data\processed\scaler.pkl"
)

encoder = joblib.load(
    r"D:\insurance\data\processed\encoder.pkl"
)

# 2. Create sample insurance input
input_data = pd.DataFrame({
    "Exposure": [0.75],
    "VehPower": [6],
    "VehAge": [2],
    "DrivAge": [52],
    "BonusMalus": [50],
    "Density": [54],
    "Area": ["B"],
    "VehBrand": ["B12"],
    "VehGas": ["Diesel"],
    "Region": ["R22"]
})

# 3. Define numerical and categorical features
numerical_features = [
    "Exposure", "VehPower", "VehAge",
    "DrivAge", "BonusMalus", "Density"
]

categorical_features = [
    "Area", "VehBrand", "VehGas", "Region"
]

# 4. Scale numerical features
numerical_scaled = scaler.transform(
    input_data[numerical_features]
)

numerical_scaled = pd.DataFrame(
    numerical_scaled,
    columns=numerical_features
)

# 5. Encode categorical features
categorical_encoded = encoder.transform(
    input_data[categorical_features]
)

encoded_columns = encoder.get_feature_names_out(
    categorical_features
)

categorical_encoded = pd.DataFrame(
    categorical_encoded,
    columns=encoded_columns
)

# 6. Combine numerical and categorical features
final_input = pd.concat(
    [numerical_scaled, categorical_encoded],
    axis=1
)

# 7. Ensure feature order matches training data
final_input = final_input.reindex(
    columns=numerical_features + list(encoded_columns),
    fill_value=0
)

# 8. Convert DataFrame into NumPy array
final_input_array = final_input.to_numpy()

# 9. Generate prediction
prediction = model.predict(final_input_array)[0]

# 10. Calculate claim probability
probability = model.predict_proba(final_input_array)[0][1]

# 11. Display final result
print("=" * 45)
print("       MOTOR INSURANCE CLAIM PREDICTION")
print("=" * 45)

print("\nInput Policy Details:")
display(input_data)

print("\nPrediction Result:")

if prediction == 1:
    print("Claim Status: CLAIM")
else:
    print("Claim Status: NO CLAIM")

print(f"Claim Probability: {probability * 100:.2f}%")

print("\n" + "=" * 45)
print("       PREDICTION COMPLETED")
print("=" * 45)

