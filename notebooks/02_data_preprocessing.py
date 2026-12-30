#!/usr/bin/env python
# coding: utf-8

# In[5]:


# Verify the active Python interpreter
import sys

print("Python Executable:", sys.executable)


# In[6]:


# Import required libraries
import numpy as np
import pandas as pd

# Load the original insurance dataset
df = pd.read_csv("../data/raw/motor_insurance.csv")

# Display first five rows
df.head()


# In[7]:


# Create target variable
df["HasClaim"] = (df["ClaimNb"] > 0).astype(int)

# Remove unnecessary columns
df = df.drop(columns=["IDpol", "ClaimNb"])

# Display updated dataset
df.head()


# In[8]:


# Separate input features
X = df.drop(columns=["HasClaim"])

# Separate target variable
y = df["HasClaim"]


# In[9]:


# Identify numerical columns
numerical_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

# Identify categorical columns
categorical_features = X.select_dtypes(
    include=["str"]
).columns.tolist()

print("Numerical Features:", numerical_features)
print("Categorical Features:", categorical_features)


# In[10]:


from sklearn.preprocessing import StandardScaler

# Create StandardScaler object
scaler = StandardScaler()


# In[11]:


from sklearn.model_selection import train_test_split

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# In[12]:


# Fit scaler on training data and transform it
X_train[numerical_features] = scaler.fit_transform(
    X_train[numerical_features]
)

# Transform testing data using training statistics
X_test[numerical_features] = scaler.transform(
    X_test[numerical_features]
)


# In[13]:


from sklearn.preprocessing import OneHotEncoder

# Create OneHotEncoder object
encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)


# In[14]:


# Fit encoder on training data and transform it
X_train_encoded = encoder.fit_transform(
    X_train[categorical_features]
)

# Transform testing data using the fitted encoder
X_test_encoded = encoder.transform(
    X_test[categorical_features]
)


# In[15]:


# Create the OneHotEncoder object.

from sklearn.preprocessing import OneHotEncoder

encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)


# In[16]:


# Combine numerical and encoded categorical features
X_train_final = np.concatenate(
    [X_train[numerical_features].values, X_train_encoded],
    axis=1
)

X_test_final = np.concatenate(
    [X_test[numerical_features].values, X_test_encoded],
    axis=1
)


# In[17]:


# Check shapes of final datasets
print("X_train_final:", X_train_final.shape)
print("X_test_final:", X_test_final.shape)

print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

# Check missing and infinite values
print("Missing values:", np.isnan(X_train_final).sum())
print("Infinite values:", np.isinf(X_train_final).sum())


# In[18]:


# Save training and testing datasets
np.savez_compressed(
    "../data/processed/insurance_preprocessed.npz",
    X_train=X_train_final,
    X_test=X_test_final,
    y_train=y_train.to_numpy(),
    y_test=y_test.to_numpy()
)

