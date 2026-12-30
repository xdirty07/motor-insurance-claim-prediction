#!/usr/bin/env python
# coding: utf-8

# In[1]:


import sys
import os

print("Python Executable:", sys.executable)
print("Virtual Environment:", os.environ.get("VIRTUAL_ENV"))
print("Python Version:", sys.version)


# In[2]:


import numpy as np
import pandas as pd
import matplotlib
import seaborn as sns
import sklearn
import sys

print("Python:", sys.version)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Matplotlib:", matplotlib.__version__)
print("Seaborn:", sns.__version__)
print("Scikit-learn:", sklearn.__version__)

print("\nAll libraries imported successfully!")


# In[3]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("../data/raw/motor_insurance.csv")

# Display first 5 rows
df.head()


# In[4]:


df.shape


# In[5]:


df.columns.tolist()


# In[6]:


df.info()


# In[9]:


missing_values=df.isnull().sum()
print(missing_values)


# In[10]:


# Check duplicate records
duplicate_count = df.duplicated().sum()

print("Total Duplicate Rows:", duplicate_count)


# In[12]:


df.describe()


# In[14]:


#Categorical Features Analysis
categorical_columns = df.select_dtypes(include="str").columns

for col in categorical_columns:
    print(f"\nColumn: {col}")
    print("Unique Values:", df[col].nunique())
    print(df[col].value_counts())


# Data Understanding:
# 1. Dataset contains 678,013 rows and 12 columns.
# 2. No missing values.
# 3. No duplicate rows.
# 4. 8 numerical and 4 categorical columns.
# 5. ClaimNb median = 0.
# 6. Exposure represents insurance coverage duration.
# 7. Density appears potentially right-skewed.
# 8. VehAge maximum = 100; requires investigation.

# In[15]:


# Plot categorical feature distributions
for col in categorical_columns:

    # Create figure for each categorical column
    plt.figure(figsize=(10, 5))

    # Count observations in each category
    sns.countplot(
        data=df,
        x=col,
        order=df[col].value_counts().index
    )

    # Add plot title and axis labels
    plt.title(f"Distribution of {col}")
    plt.xlabel(col)
    plt.ylabel("Count")

    # Rotate x-axis labels for better readability
    plt.xticks(rotation=45)

    # Display the plot
    plt.show()


# In[16]:


# Select numerical columns from the dataset
numerical_columns = df.select_dtypes(include=np.number).columns

# Remove IDpol because it is an identifier, not a meaningful measurement
numerical_columns = numerical_columns.drop("IDpol")

# Plot histograms for numerical features
for col in numerical_columns:

    # Create a separate figure for each feature
    plt.figure(figsize=(8, 4))

    # Plot the frequency distribution
    sns.histplot(data=df, x=col, bins=50, kde=True)

    # Add title and axis labels
    plt.title(f"Distribution of {col}")
    plt.xlabel(col)
    plt.ylabel("Frequency")

    # Display the plot
    plt.show()


# Numerical Feature Analysis:
# 
# 1. ClaimNb: Highly right-skewed, mostly zero.
# 2. Exposure: Concentration near 1.
# 3. VehPower: Discrete distribution.
# 4. VehAge: Right-skewed, maximum 100.
# 5. DrivAge: Approximately bell-shaped.
# 6. BonusMalus: Highly right-skewed.
# 7. Density: Highly right-skewed.
# 
# Potential issues:
# - Extreme values
# - Skewness
# - Class imbalance after creating HasClaim

# In[17]:


# Select features that showed potentially unusual extreme values
features_to_check = ["VehAge", "BonusMalus", "Density"]

# Calculate detailed descriptive statistics
for col in features_to_check:

    print(f"\n--- {col} ---")

    # Display important percentiles and maximum value
    print(
        df[col].describe(
            percentiles=[0.90, 0.95, 0.99, 0.999]
        )
    )

    # Display the 10 highest observations
    print("\nTop 10 values:")
    print(df[col].nlargest(10).values)


# In[18]:


# Count observations having extreme values in selected features

# Check how frequently maximum values occur
print("VehAge = 100:", (df["VehAge"] == 100).sum())

print("BonusMalus >= 150:", (df["BonusMalus"] >= 150).sum())

print("Density = 27000:", (df["Density"] == 27000).sum())


# In[19]:


# Select numerical features for IQR-based outlier detection
features = ["VehAge", "BonusMalus", "Density"]

# Calculate IQR boundaries for each feature
for col in features:

    # Calculate first and third quartiles
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)

    # Calculate interquartile range
    IQR = Q3 - Q1

    # Calculate lower and upper outlier boundaries
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    # Count observations outside the boundaries
    outliers = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()

    # Display results
    print(f"\nFeature: {col}")
    print("Q1:", Q1)
    print("Q3:", Q3)
    print("IQR:", IQR)
    print("Lower Bound:", lower_bound)
    print("Upper Bound:", upper_bound)
    print("Outliers:", outliers)


# In[20]:


# Select features for boxplot visualization
features = ["VehAge", "BonusMalus", "Density"]

# Create boxplots to visualize potential outliers
for col in features:

    # Create a separate figure for each feature
    plt.figure(figsize=(9, 4))

    # Draw the boxplot
    sns.boxplot(x=df[col])

    # Add title and axis label
    plt.title(f"Boxplot of {col}")
    plt.xlabel(col)

    # Display the plot
    plt.show()


# IQR Method:
# IQR = Q3 - Q1
# 
# Lower Bound = Q1 - 1.5 * IQR
# Upper Bound = Q3 + 1.5 * IQR
# 
# Observations outside these boundaries are
# statistically flagged as potential outliers.
# 
# Important:
# Outlier does not necessarily mean incorrect data.

# In[21]:


#Categorical Features Analysis
categorical_columns = df.select_dtypes(include="str").columns

for col in categorical_columns:
    print(f"\nColumn: {col}")
    print("Unique Values:", df[col].nunique())
    print(df[col].value_counts())


# In[22]:


# Create binary target variable from ClaimNb
df["HasClaim"] = (df["ClaimNb"] > 0).astype(int)

# Display ClaimNb and HasClaim together
print(df[["ClaimNb", "HasClaim"]].head())

# Count records in each target class
print("\nTarget Class Distribution:")
print(df["HasClaim"].value_counts())

# Calculate percentage of each target class
print("\nTarget Class Percentage:")
print(df["HasClaim"].value_counts(normalize=True) * 100)


# In[23]:


# Calculate the count of each target class
target_counts = df["HasClaim"].value_counts()

# Create a figure for the target distribution
plt.figure(figsize=(7, 5))

# Plot the class distribution
sns.countplot(data=df, x="HasClaim")

# Add plot title and axis labels
plt.title("Distribution of Insurance Claims")
plt.xlabel("HasClaim (0 = No Claim, 1 = Claim)")
plt.ylabel("Number of Policies")

# Display the plot
plt.show()


# In[24]:


# Create a figure for driver age vs claim occurrence
plt.figure(figsize=(9, 5))

# Compare driver age distributions across target classes
sns.boxplot(data=df, x="HasClaim", y="DrivAge")

# Add plot title and axis labels
plt.title("Driver Age vs Insurance Claim")
plt.xlabel("HasClaim (0 = No Claim, 1 = Claim)")
plt.ylabel("Driver Age")

# Display the plot
plt.show()


# In[25]:


# Create a figure for vehicle age vs claim occurrence
plt.figure(figsize=(9, 5))

# Compare vehicle age distributions across target classes
sns.boxplot(data=df, x="HasClaim", y="VehAge")

# Add plot title and axis labels
plt.title("Vehicle Age vs Insurance Claim")
plt.xlabel("HasClaim (0 = No Claim, 1 = Claim)")
plt.ylabel("Vehicle Age")

# Display the plot
plt.show()


# In[26]:


# Create a figure for BonusMalus vs claim occurrence
plt.figure(figsize=(9, 5))

# Compare BonusMalus distributions across target classes
sns.boxplot(data=df, x="HasClaim", y="BonusMalus")

# Add plot title and axis labels
plt.title("BonusMalus vs Insurance Claim")
plt.xlabel("HasClaim (0 = No Claim, 1 = Claim)")
plt.ylabel("BonusMalus")

# Display the plot
plt.show()


# In[27]:


# Create a figure for Exposure vs claim occurrence
plt.figure(figsize=(9, 5))

# Compare exposure distributions across target classes
sns.boxplot(data=df, x="HasClaim", y="Exposure")

# Add plot title and axis labels
plt.title("Exposure vs Insurance Claim")
plt.xlabel("HasClaim (0 = No Claim, 1 = Claim)")
plt.ylabel("Exposure (Years)")

# Display the plot
plt.show()


# In[28]:


# Create a figure for vehicle power vs claim occurrence
plt.figure(figsize=(10, 5))

# Compare vehicle power distributions across target classes
sns.boxplot(data=df, x="HasClaim", y="VehPower")

# Add plot title and axis labels
plt.title("Vehicle Power vs Insurance Claim")
plt.xlabel("HasClaim (0 = No Claim, 1 = Claim)")
plt.ylabel("Vehicle Power")

# Display the plot
plt.show()


# In[29]:


# Create a figure for population density vs claim occurrence
plt.figure(figsize=(9, 5))

# Compare density distributions across target classes
sns.boxplot(data=df, x="HasClaim", y="Density")

# Add plot title and axis labels
plt.title("Population Density vs Insurance Claim")
plt.xlabel("HasClaim (0 = No Claim, 1 = Claim)")
plt.ylabel("Population Density")

# Display the plot
plt.show()


# In[30]:


# Calculate claim rate for each geographical area
area_claim_rate = df.groupby("Area")["HasClaim"].mean() * 100

# Display claim rate in descending order
print("Claim Rate by Area:")
print(area_claim_rate.sort_values(ascending=False))

# Plot claim rate for each area
plt.figure(figsize=(9, 5))

# Create a bar plot of area-wise claim rates
sns.barplot(x=area_claim_rate.index, y=area_claim_rate.values)

# Add plot title and axis labels
plt.title("Claim Rate by Area")
plt.xlabel("Area")
plt.ylabel("Claim Rate (%)")

# Display the plot
plt.show()


# In[31]:


# Calculate claim rate for each fuel type
vehgas_claim_rate = df.groupby("VehGas")["HasClaim"].mean() * 100

# Display claim rates in descending order
print("Claim Rate by Fuel Type:")
print(vehgas_claim_rate.sort_values(ascending=False))

# Create a figure for fuel-type claim rates
plt.figure(figsize=(8, 5))

# Plot claim rate for each fuel category
sns.barplot(x=vehgas_claim_rate.index, y=vehgas_claim_rate.values)

# Add plot title and axis labels
plt.title("Claim Rate by Vehicle Fuel Type")
plt.xlabel("Vehicle Fuel Type")
plt.ylabel("Claim Rate (%)")

# Display the plot
plt.show()


# In[32]:


# Calculate claim rate for each vehicle brand
brand_claim_rate = df.groupby("VehBrand")["HasClaim"].mean() * 100

# Display claim rates in descending order
print("Claim Rate by Vehicle Brand:")
print(brand_claim_rate.sort_values(ascending=False))

# Create a figure for vehicle brand claim rates
plt.figure(figsize=(11, 5))

# Plot claim rate for each vehicle brand
sns.barplot(
    x=brand_claim_rate.index,
    y=brand_claim_rate.values
)

# Add plot title and axis labels
plt.title("Claim Rate by Vehicle Brand")
plt.xlabel("Vehicle Brand")
plt.ylabel("Claim Rate (%)")

# Rotate labels for readability
plt.xticks(rotation=45)

# Display the plot
plt.show()


# In[33]:


# Calculate claim rate for each region
region_claim_rate = df.groupby("Region")["HasClaim"].mean() * 100

# Display claim rates in descending order
print("Claim Rate by Region:")
print(region_claim_rate.sort_values(ascending=False))

# Create a figure for regional claim rates
plt.figure(figsize=(13, 6))

# Plot claim rate for each region
sns.barplot(
    x=region_claim_rate.index,
    y=region_claim_rate.values
)

# Add plot title and axis labels
plt.title("Claim Rate by Region")
plt.xlabel("Region")
plt.ylabel("Claim Rate (%)")

# Rotate region labels for readability
plt.xticks(rotation=45)

# Display the plot
plt.show()


# In[34]:


# Select numerical columns for correlation analysis
# Exclude IDpol because it is only an identifier
# Exclude ClaimNb and HasClaim because they are target-related columns
numerical_features = df.select_dtypes(include=np.number).columns.drop(
    ["IDpol", "ClaimNb", "HasClaim"]
)

# Calculate Spearman correlation between numerical features
correlation_matrix = df[numerical_features].corr(method="spearman")

# Create a figure for the correlation heatmap
plt.figure(figsize=(10, 7))

# Visualize the correlation matrix
sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

# Add plot title
plt.title("Spearman Correlation Heatmap")

# Display the plot
plt.show()


# In[35]:


# Select numerical features and include the target variable
target_corr_features = numerical_features.tolist() + ["HasClaim"]

# Calculate Spearman correlation with the target
target_correlation = (
    df[target_corr_features]
    .corr(method="spearman")["HasClaim"]
    .drop("HasClaim")
    .sort_values(ascending=False)
)

# Display correlation values
print("Spearman Correlation with HasClaim:")
print(target_correlation)

# Visualize feature-target correlations
plt.figure(figsize=(9, 5))

# Create a horizontal bar plot
sns.barplot(
    x=target_correlation.values,
    y=target_correlation.index
)

# Add title and axis labels
plt.title("Numerical Feature Correlation with HasClaim")
plt.xlabel("Spearman Correlation")
plt.ylabel("Numerical Features")

# Display the plot
plt.show()


# In[36]:


# Divide exposure into meaningful duration intervals
df["ExposureGroup"] = pd.cut(
    df["Exposure"],
    bins=[0, 0.25, 0.50, 0.75, 1.00, float("inf")],
    labels=["0-0.25", "0.25-0.50", "0.50-0.75", "0.75-1.00", "Above 1.00"],
    include_lowest=True
)

# Calculate claim rate and policy count for each exposure group
exposure_analysis = df.groupby(
    "ExposureGroup",
    observed=False
).agg(
    Policy_Count=("HasClaim", "count"),
    Claim_Rate=("HasClaim", "mean")
)

# Convert claim rate into percentage
exposure_analysis["Claim_Rate"] *= 100

# Display the results
print(exposure_analysis)

# Plot claim rate across exposure groups
plt.figure(figsize=(9, 5))

sns.barplot(
    data=exposure_analysis.reset_index(),
    x="ExposureGroup",
    y="Claim_Rate"
)

# Add title and axis labels
plt.title("Claim Rate by Exposure Duration")
plt.xlabel("Exposure Duration (Years)")
plt.ylabel("Claim Rate (%)")

# Display the plot
plt.show()


# In[37]:


# Group policies by exposure duration
frequency_analysis = df.groupby(
    "ExposureGroup",
    observed=False
).agg(
    Policy_Count=("ClaimNb", "count"),
    Total_Claims=("ClaimNb", "sum"),
    Total_Exposure=("Exposure", "sum")
)

# Calculate claims per policy-year
frequency_analysis["Claim_Frequency"] = (
    frequency_analysis["Total_Claims"] /
    frequency_analysis["Total_Exposure"]
)

# Display the exposure-adjusted claim frequency
print(frequency_analysis)


# In[38]:


# Count policies for each number of claims
claim_count = df["ClaimNb"].value_counts().sort_index()

# Display the claim count distribution
print("Claim Count Distribution:")
print(claim_count)

# Calculate percentage of policies for each claim count
print("\nClaim Count Percentage:")
print((claim_count / len(df)) * 100)

# Create a figure for claim count distribution
plt.figure(figsize=(9, 5))

# Plot the frequency of each claim count
sns.barplot(x=claim_count.index, y=claim_count.values)

# Add plot title and axis labels
plt.title("Distribution of Number of Insurance Claims")
plt.xlabel("Number of Claims")
plt.ylabel("Number of Policies")

# Display the plot
plt.show()


# 
# # Exploratory Data Analysis — Insurance Claim Prediction
# 
# ## 1. Dataset Overview
# - Total records: 678,013
# - Total original features: 12
# - Numerical features: 8
# - Categorical features: 4
# - Missing values: 0
# - Duplicate rows: 0
# 
# ## 2. Target Variable
# Created `HasClaim` from `ClaimNb`.
# 
# - No Claim (0): 643,953 (94.98%)
# - Claim (1): 34,060 (5.02%)
# 
# The dataset has significant class imbalance.
# 
# ## 3. Numerical Feature Findings
# - ClaimNb, VehAge, BonusMalus and Density show right-skewed distributions.
# - DrivAge is approximately bell-shaped.
# - VehPower is discrete.
# - Exposure has a prominent concentration near one year.
# 
# ## 4. Outlier Findings
# IQR identified potential outliers in:
# - VehAge: 3,114
# - BonusMalus: 62,384
# - Density: 77,566
# 
# Outliers were not removed because extreme values may represent genuine observations.
# 
# ## 5. Categorical Feature Findings
# - Area F has the highest observed claim rate.
# - Regular fuel has a higher claim rate than Diesel.
# - B5 has the highest observed brand-wise claim rate.
# - R53 has the highest observed regional claim rate.
# 
# ## 6. Correlation Findings
# - DrivAge and BonusMalus: -0.57
# - Exposure and HasClaim: +0.0713 (Spearman)
# - BonusMalus and HasClaim: +0.0378 (Spearman)
# 
# No severe pairwise numerical correlation was observed.
# 
# ## 7. Exposure Analysis
# Claim probability generally increased across exposure groups up to one year, while annualized claim frequency decreased.
# 
# These are descriptive associations and do not establish causation.
# 
# ## 8. Conclusion
# The dataset is suitable for developing an imbalanced binary insurance claim classification model.
# 
# Important challenges:
# - Class imbalance
# - Skewed numerical features
# - Potential outliers
# - Feature encoding
# - Model evaluation and threshold selection
# 

# In[ ]:




