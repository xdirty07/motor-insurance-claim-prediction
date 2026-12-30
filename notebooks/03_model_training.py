#!/usr/bin/env python
# coding: utf-8

# In[2]:


# Import required libraries
import numpy as np
import pandas as pd

# Load preprocessed dataset
data = np.load("../data/processed/insurance_preprocessed.npz")

# Extract training and testing data
X_train = data["X_train"]
X_test = data["X_test"]
y_train = data["y_train"]
y_test = data["y_test"]


# In[3]:


# Import Logistic Regression
from sklearn.linear_model import LogisticRegression

# Create Logistic Regression model
model = LogisticRegression(
    max_iter=1000,
    random_state=42
)


# In[4]:


# Train the Logistic Regression model
model.fit(X_train, y_train)


# In[5]:


# Make predictions on testing data
y_pred = model.predict(X_test)

# Display first 20 predictions
print(y_pred[:20])


# In[6]:


from sklearn.metrics import accuracy_score

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)


# In[7]:


from sklearn.metrics import confusion_matrix

# Calculate confusion matrix
cm = confusion_matrix(y_test, y_pred)

print(cm)


# In[8]:


from sklearn.metrics import precision_score, recall_score, f1_score

# Calculate evaluation metrics
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("Precision:", precision)
print("Recall:", recall)
print("F1-Score:", f1)


# In[9]:


from sklearn.metrics import classification_report

# Generate classification report
report = classification_report(
    y_test,
    y_pred,
    target_names=["No Claim", "Claim"]
)

print(report)


# In[10]:


# Predict class probabilities
y_prob = model.predict_proba(X_test)[:, 1]

# Display first 10 claim probabilities
print(y_prob[:10])


# In[11]:


from sklearn.metrics import roc_auc_score, average_precision_score

# Calculate ROC-AUC
roc_auc = roc_auc_score(y_test, y_prob)

# Calculate PR-AUC (Average Precision)
pr_auc = average_precision_score(y_test, y_prob)

print("ROC-AUC:", roc_auc)
print("PR-AUC:", pr_auc)


# In[12]:


# Set a new classification threshold
threshold = 0.05

# Generate predictions using the new threshold
y_pred_05 = (y_prob >= threshold).astype(int)

# Evaluate the new predictions
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_05))
print("Precision:", precision_score(y_test, y_pred_05))
print("Recall:", recall_score(y_test, y_pred_05))
print("F1-Score:", f1_score(y_test, y_pred_05))


# In[13]:


from sklearn.model_selection import train_test_split

# Split training data into training and validation sets
X_subtrain, X_val, y_subtrain, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)


# In[14]:


# Create a fresh Logistic Regression model
model_val = LogisticRegression(
    max_iter=1000,
    random_state=42
)

# Train using only sub-training data
model_val.fit(X_subtrain, y_subtrain)


# In[15]:


# Predict claim probabilities on validation data
y_val_prob = model_val.predict_proba(X_val)[:, 1]

# Display first 10 probabilities
print(y_val_prob[:10])


# In[16]:


from sklearn.metrics import precision_score, recall_score, f1_score

# Define thresholds for comparison
thresholds = [0.01, 0.02, 0.03, 0.04, 0.05, 0.10, 0.20, 0.30, 0.50]

for threshold in thresholds:

    # Generate predictions using current threshold
    y_val_pred = (y_val_prob >= threshold).astype(int)

    # Calculate evaluation metrics
    precision = precision_score(y_val, y_val_pred, zero_division=0)
    recall = recall_score(y_val, y_val_pred)
    f1 = f1_score(y_val, y_val_pred, zero_division=0)

    print(
        f"Threshold: {threshold:.2f} | "
        f"Precision: {precision:.4f} | "
        f"Recall: {recall:.4f} | "
        f"F1: {f1:.4f}"
    )


# In[17]:


# Select the best threshold based on validation F1-score
best_threshold = 0.05

print("Selected Threshold:", best_threshold)


# In[18]:


# Generate claim probabilities on test data
y_test_prob = model_val.predict_proba(X_test)[:, 1]

# Apply the selected threshold
y_test_pred = (y_test_prob >= best_threshold).astype(int)


# In[19]:


from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score
)

# Calculate confusion matrix
cm = confusion_matrix(y_test, y_test_pred)

# Calculate evaluation metrics
print("Confusion Matrix:\n", cm)

print("\nAccuracy:", accuracy_score(y_test, y_test_pred))
print("Precision:", precision_score(y_test, y_test_pred))
print("Recall:", recall_score(y_test, y_test_pred))
print("F1-Score:", f1_score(y_test, y_test_pred))

# Classification report
print("\nClassification Report:\n")
print(classification_report(
    y_test,
    y_test_pred,
    target_names=["No Claim", "Claim"]
))


# In[20]:


# Store Logistic Regression evaluation results
baseline_results = {
    "Model": "Logistic Regression",
    "Threshold": best_threshold,
    "Accuracy": accuracy_score(y_test, y_test_pred),
    "Precision": precision_score(y_test, y_test_pred),
    "Recall": recall_score(y_test, y_test_pred),
    "F1_Score": f1_score(y_test, y_test_pred)
}

# Convert results into a DataFrame
results_df = pd.DataFrame([baseline_results])

# Display results
results_df


# In[21]:


# Save baseline results
results_df.to_csv(
    "../data/processed/logistic_regression_results.csv",
    index=False
)


# In[22]:


from sklearn.tree import DecisionTreeClassifier

dt_model = DecisionTreeClassifier(
    class_weight="balanced",
    random_state=42
)


# Train Decision Tree Model

# In[23]:


dt_model.fit(X_train, y_train)


# In[24]:


import time

start_time = time.time()

dt_model.fit(X_train, y_train)

end_time = time.time()

print("Training time:", round(end_time - start_time, 2), "seconds")


# In[ ]:


print("Number of features:", dt_model.n_features_in_)
print("Number of classes:", dt_model.classes_)


# In[ ]:


y_pred_dt = dt_model.predict(X_test)


# In[ ]:


from sklearn.metrics import accuracy_score

dt_accuracy = accuracy_score(y_test, y_pred_dt)

print("Decision Tree Accuracy:", dt_accuracy)


# In[ ]:


from sklearn.metrics import confusion_matrix

cm_dt = confusion_matrix(y_test, y_pred_dt)

print(cm_dt)


# In[ ]:


# Calculate Precision, Recall and F1-score
from sklearn.metrics import precision_score, recall_score, f1_score

dt_precision = precision_score(y_test, y_pred_dt)
dt_recall = recall_score(y_test, y_pred_dt)
dt_f1 = f1_score(y_test, y_pred_dt)


# In[ ]:


# Calculate Precision, Recall and F1-score for Decision Tree
from sklearn.metrics import precision_score, recall_score, f1_score

dt_precision = precision_score(y_test, y_pred_dt)
dt_recall = recall_score(y_test, y_pred_dt)
dt_f1 = f1_score(y_test, y_pred_dt)

print("Precision:", dt_precision)
print("Recall:", dt_recall)
print("F1 Score:", dt_f1)


# In[ ]:


# Generate claim probabilities for the test dataset
y_prob_dt = dt_model.predict_proba(X_test)[:, 1]

# Display the first 10 claim probabilities
print(y_prob_dt[:10])


# In[ ]:


# Check how many unique claim probabilities the model predicts
print("Unique probabilities:", np.unique(y_prob_dt)[:20])


# In[ ]:


# Calculate ROC-AUC score for Decision Tree
from sklearn.metrics import roc_auc_score

dt_roc_auc = roc_auc_score(y_test, y_prob_dt)

print("Decision Tree ROC-AUC:", dt_roc_auc)


# In[ ]:


# Calculate Precision-Recall AUC using Average Precision
from sklearn.metrics import average_precision_score

dt_pr_auc = average_precision_score(y_test, y_prob_dt)

print("Decision Tree PR-AUC:", dt_pr_auc)


# In[ ]:


# Generate a detailed classification report for Decision Tree
from sklearn.metrics import classification_report

print(classification_report(
    y_test,
    y_pred_dt,
    target_names=["No Claim", "Claim"]
))


# In[ ]:


# Visualize the first 3 levels of the trained Decision Tree
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

plt.figure(figsize=(20, 10))

plot_tree(
    dt_model,
    max_depth=3,
    filled=True,
    class_names=["No Claim", "Claim"],
    rounded=True,
    fontsize=8
)

plt.show()


# In[ ]:


# Calculate Gini Impurity for a given class distribution
def calculate_gini(no_claim, claim):
    total = no_claim + claim

    p0 = no_claim / total
    p1 = claim / total

    gini = 1 - (p0**2 + p1**2)

    return gini


# Calculate parent node Gini
parent_gini = calculate_gini(80, 20)


# Calculate left and right child Gini
left_gini = calculate_gini(75, 5)
right_gini = calculate_gini(5, 15)


# Calculate weighted average of child Gini
left_weight = 80 / 100
right_weight = 20 / 100

weighted_child_gini = (
    left_weight * left_gini +
    right_weight * right_gini
)


# Calculate Gini Reduction
gini_reduction = parent_gini - weighted_child_gini


# Display results
print("Parent Gini:", parent_gini)
print("Left Gini:", left_gini)
print("Right Gini:", right_gini)
print("Weighted Child Gini:", weighted_child_gini)
print("Gini Reduction:", gini_reduction)


# In[ ]:


# Compare Gini Reduction values of three candidate splits
split_a = 0.08
split_b = 0.15
split_c = 0.22

# Store all candidate splits
split_scores = {
    "Split A": split_a,
    "Split B": split_b,
    "Split C": split_c
}

# Select the split with maximum Gini Reduction
best_split = max(split_scores, key=split_scores.get)

print("Best Split:", best_split)
print("Gini Reduction:", split_scores[best_split])


# In[ ]:


# Calculate Entropy for a binary classification node
import numpy as np

def calculate_entropy(no_claim, claim):
    total = no_claim + claim

    p0 = no_claim / total
    p1 = claim / total

    entropy = 0

    if p0 > 0:
        entropy -= p0 * np.log2(p0)

    if p1 > 0:
        entropy -= p1 * np.log2(p1)

    return entropy


# Calculate entropy for 80 No Claim and 20 Claim records
entropy = calculate_entropy(80, 20)

print("Entropy:", entropy)


# In[ ]:


# Calculate Information Gain for a candidate split

# Calculate parent entropy
parent_entropy = calculate_entropy(80, 20)

# Calculate left and right child entropy
left_entropy = calculate_entropy(75, 5)
right_entropy = calculate_entropy(5, 15)

# Calculate weighted child entropy
weighted_child_entropy = (
    (80 / 100) * left_entropy +
    (20 / 100) * right_entropy
)

# Calculate Information Gain
information_gain = parent_entropy - weighted_child_entropy

print("Parent Entropy:", parent_entropy)
print("Left Entropy:", left_entropy)
print("Right Entropy:", right_entropy)
print("Weighted Child Entropy:", weighted_child_entropy)
print("Information Gain:", information_gain)


# Entropy-based Decision Tree

# In[ ]:


# Initialize Decision Tree using Entropy as the splitting criterion
from sklearn.tree import DecisionTreeClassifier

dt_entropy = DecisionTreeClassifier(
    criterion="entropy",
    class_weight="balanced",
    random_state=42
)


# In[ ]:


# Import required libraries
import time
import numpy as np
import pandas as pd

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report
)

# 1. Initialize Entropy-based Decision Tree
dt_entropy = DecisionTreeClassifier(
    criterion="entropy",
    class_weight="balanced",
    random_state=42
)

# 2. Train the model and measure training time
start_time = time.time()

dt_entropy.fit(X_train, y_train)

end_time = time.time()

training_time = end_time - start_time

# 3. Generate predictions
y_pred_entropy = dt_entropy.predict(X_test)

# 4. Generate claim probabilities
y_prob_entropy = dt_entropy.predict_proba(X_test)[:, 1]

# 5. Calculate evaluation metrics
entropy_accuracy = accuracy_score(y_test, y_pred_entropy)
entropy_precision = precision_score(y_test, y_pred_entropy, zero_division=0)
entropy_recall = recall_score(y_test, y_pred_entropy, zero_division=0)
entropy_f1 = f1_score(y_test, y_pred_entropy, zero_division=0)
entropy_roc_auc = roc_auc_score(y_test, y_prob_entropy)
entropy_pr_auc = average_precision_score(y_test, y_prob_entropy)

# 6. Display training information
print("Training Time:", round(training_time, 2), "seconds")
print("Number of Features:", dt_entropy.n_features_in_)
print("Number of Classes:", dt_entropy.classes_)

# 7. Display evaluation metrics
print("\n--- Entropy Decision Tree Results ---")
print("Accuracy:", entropy_accuracy)
print("Precision:", entropy_precision)
print("Recall:", entropy_recall)
print("F1 Score:", entropy_f1)
print("ROC-AUC:", entropy_roc_auc)
print("PR-AUC:", entropy_pr_auc)

# 8. Display confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_entropy))

# 9. Display classification report
print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred_entropy,
    target_names=["No Claim", "Claim"],
    zero_division=0
))


# In[ ]:


# Calculate Decision Tree accuracy on training data
y_train_pred_dt = dt_model.predict(X_train)

train_accuracy_dt = accuracy_score(y_train, y_train_pred_dt)

print("Training Accuracy:", train_accuracy_dt)
print("Test Accuracy:", accuracy_score(y_test, y_pred_dt))


# In[ ]:


# Train and evaluate a Decision Tree with maximum depth of 3

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Initialize the model
dt_depth3 = DecisionTreeClassifier(
    max_depth=3,
    criterion="gini",
    class_weight="balanced",
    random_state=42
)

# Train the model
dt_depth3.fit(X_train, y_train)

# Generate predictions
y_train_pred_depth3 = dt_depth3.predict(X_train)
y_test_pred_depth3 = dt_depth3.predict(X_test)

# Calculate training and test accuracy
train_acc_depth3 = accuracy_score(y_train, y_train_pred_depth3)
test_acc_depth3 = accuracy_score(y_test, y_test_pred_depth3)

# Display accuracy
print("Training Accuracy:", train_acc_depth3)
print("Test Accuracy:", test_acc_depth3)

# Check tree complexity
print("Actual Tree Depth:", dt_depth3.get_depth())
print("Number of Leaves:", dt_depth3.get_n_leaves())


# In[ ]:


# Evaluate the depth-3 Decision Tree using classification metrics

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

# Generate claim probabilities
y_prob_depth3 = dt_depth3.predict_proba(X_test)[:, 1]

# Calculate evaluation metrics
depth3_accuracy = accuracy_score(y_test, y_test_pred_depth3)
depth3_precision = precision_score(y_test, y_test_pred_depth3, zero_division=0)
depth3_recall = recall_score(y_test, y_test_pred_depth3, zero_division=0)
depth3_f1 = f1_score(y_test, y_test_pred_depth3, zero_division=0)
depth3_roc_auc = roc_auc_score(y_test, y_prob_depth3)
depth3_pr_auc = average_precision_score(y_test, y_prob_depth3)

# Display evaluation metrics
print("--- Depth-3 Decision Tree Results ---")
print("Accuracy:", depth3_accuracy)
print("Precision:", depth3_precision)
print("Recall:", depth3_recall)
print("F1 Score:", depth3_f1)
print("ROC-AUC:", depth3_roc_auc)
print("PR-AUC:", depth3_pr_auc)

# Display confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_test_pred_depth3))

# Display classification report
print("\nClassification Report:")
print(classification_report(
    y_test,
    y_test_pred_depth3,
    target_names=["No Claim", "Claim"],
    zero_division=0
))


# In[ ]:


# Train and evaluate a Decision Tree with maximum depth of 5

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

# 1. Initialize the model
dt_depth5 = DecisionTreeClassifier(
    max_depth=5,
    criterion="gini",
    class_weight="balanced",
    random_state=42
)

# 2. Train the model
dt_depth5.fit(X_train, y_train)

# 3. Generate predictions
y_train_pred_depth5 = dt_depth5.predict(X_train)
y_test_pred_depth5 = dt_depth5.predict(X_test)

# 4. Generate claim probabilities
y_prob_depth5 = dt_depth5.predict_proba(X_test)[:, 1]

# 5. Calculate training and test accuracy
train_acc_depth5 = accuracy_score(y_train, y_train_pred_depth5)
test_acc_depth5 = accuracy_score(y_test, y_test_pred_depth5)

# 6. Calculate evaluation metrics
depth5_precision = precision_score(y_test, y_test_pred_depth5, zero_division=0)
depth5_recall = recall_score(y_test, y_test_pred_depth5, zero_division=0)
depth5_f1 = f1_score(y_test, y_test_pred_depth5, zero_division=0)
depth5_roc_auc = roc_auc_score(y_test, y_prob_depth5)
depth5_pr_auc = average_precision_score(y_test, y_prob_depth5)

# 7. Display model performance
print("--- Depth-5 Decision Tree Results ---")
print("Training Accuracy:", train_acc_depth5)
print("Test Accuracy:", test_acc_depth5)
print("Precision:", depth5_precision)
print("Recall:", depth5_recall)
print("F1 Score:", depth5_f1)
print("ROC-AUC:", depth5_roc_auc)
print("PR-AUC:", depth5_pr_auc)

# 8. Display tree complexity
print("\nActual Tree Depth:", dt_depth5.get_depth())
print("Number of Leaves:", dt_depth5.get_n_leaves())

# 9. Display confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_test_pred_depth5))

# 10. Display classification report
print("\nClassification Report:")
print(classification_report(
    y_test,
    y_test_pred_depth5,
    target_names=["No Claim", "Claim"],
    zero_division=0
))


# In[25]:


# Train and evaluate a Decision Tree with maximum depth of 10

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

# Initialize the Decision Tree model
dt_depth10 = DecisionTreeClassifier(
    max_depth=10,
    criterion="gini",
    class_weight="balanced",
    random_state=42
)

# Train the model
dt_depth10.fit(X_train, y_train)

# Generate training and test predictions
y_train_pred_depth10 = dt_depth10.predict(X_train)
y_test_pred_depth10 = dt_depth10.predict(X_test)

# Generate claim probabilities
y_prob_depth10 = dt_depth10.predict_proba(X_test)[:, 1]

# Calculate accuracy
train_acc_depth10 = accuracy_score(y_train, y_train_pred_depth10)
test_acc_depth10 = accuracy_score(y_test, y_test_pred_depth10)

# Calculate classification metrics
depth10_precision = precision_score(y_test, y_test_pred_depth10, zero_division=0)
depth10_recall = recall_score(y_test, y_test_pred_depth10, zero_division=0)
depth10_f1 = f1_score(y_test, y_test_pred_depth10, zero_division=0)
depth10_roc_auc = roc_auc_score(y_test, y_prob_depth10)
depth10_pr_auc = average_precision_score(y_test, y_prob_depth10)

# Display evaluation results
print("--- Depth-10 Decision Tree Results ---")
print("Training Accuracy:", train_acc_depth10)
print("Test Accuracy:", test_acc_depth10)
print("Precision:", depth10_precision)
print("Recall:", depth10_recall)
print("F1 Score:", depth10_f1)
print("ROC-AUC:", depth10_roc_auc)
print("PR-AUC:", depth10_pr_auc)

# Display tree complexity
print("\nActual Tree Depth:", dt_depth10.get_depth())
print("Number of Leaves:", dt_depth10.get_n_leaves())

# Display confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_test_pred_depth10))

# Display classification report
print("\nClassification Report:")
print(classification_report(
    y_test,
    y_test_pred_depth10,
    target_names=["No Claim", "Claim"],
    zero_division=0
))


# In[26]:


# Train and evaluate a Decision Tree with maximum depth of 15

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

# Initialize the Decision Tree model
dt_depth15 = DecisionTreeClassifier(
    max_depth=15,
    criterion="gini",
    class_weight="balanced",
    random_state=42
)

# Train the model
dt_depth15.fit(X_train, y_train)

# Generate training and test predictions
y_train_pred_depth15 = dt_depth15.predict(X_train)
y_test_pred_depth15 = dt_depth15.predict(X_test)

# Generate claim probabilities
y_prob_depth15 = dt_depth15.predict_proba(X_test)[:, 1]

# Calculate accuracy
train_acc_depth15 = accuracy_score(y_train, y_train_pred_depth15)
test_acc_depth15 = accuracy_score(y_test, y_test_pred_depth15)

# Calculate classification metrics
depth15_precision = precision_score(y_test, y_test_pred_depth15, zero_division=0)
depth15_recall = recall_score(y_test, y_test_pred_depth15, zero_division=0)
depth15_f1 = f1_score(y_test, y_test_pred_depth15, zero_division=0)
depth15_roc_auc = roc_auc_score(y_test, y_prob_depth15)
depth15_pr_auc = average_precision_score(y_test, y_prob_depth15)

# Display evaluation results
print("--- Depth-15 Decision Tree Results ---")
print("Training Accuracy:", train_acc_depth15)
print("Test Accuracy:", test_acc_depth15)
print("Precision:", depth15_precision)
print("Recall:", depth15_recall)
print("F1 Score:", depth15_f1)
print("ROC-AUC:", depth15_roc_auc)
print("PR-AUC:", depth15_pr_auc)

# Display tree complexity
print("\nActual Tree Depth:", dt_depth15.get_depth())
print("Number of Leaves:", dt_depth15.get_n_leaves())

# Display confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_test_pred_depth15))

# Display classification report
print("\nClassification Report:")
print(classification_report(
    y_test,
    y_test_pred_depth15,
    target_names=["No Claim", "Claim"],
    zero_division=0
))


# In[28]:


# Create a comparison table using the recorded Decision Tree results

dt_results = pd.DataFrame([
    {
        "Model": "Depth-3",
        "Train Accuracy": 0.759344,
        "Test Accuracy": 0.760101,
        "Precision": 0.089979,
        "Recall": 0.414269,
        "F1 Score": 0.147845,
        "ROC-AUC": 0.647605,
        "PR-AUC": 0.080377,
        "Leaves": 8
    },
    {
        "Model": "Depth-5",
        "Train Accuracy": 0.521775,
        "Test Accuracy": 0.522208,
        "Precision": 0.072900,
        "Recall": 0.726365,
        "F1 Score": 0.132501,
        "ROC-AUC": 0.673296,
        "PR-AUC": 0.099873,
        "Leaves": 32
    },
    {
        "Model": "Depth-10",
        "Train Accuracy": 0.608237,
        "Test Accuracy": 0.603726,
        "Precision": 0.080826,
        "Recall": 0.664122,
        "F1 Score": 0.144113,
        "ROC-AUC": 0.682682,
        "PR-AUC": 0.124221,
        "Leaves": 760
    },
    {
        "Model": "Depth-15",
        "Train Accuracy": 0.656791,
        "Test Accuracy": 0.635148,
        "Precision": 0.079501,
        "Recall": 0.592043,
        "F1 Score": 0.140178,
        "ROC-AUC": 0.645123,
        "PR-AUC": 0.103588,
        "Leaves": 5335
    }
])

# Display the comparison table
print(dt_results.round(4).to_string(index=False))


# In[29]:


# Visualize evaluation metrics across Decision Tree depths

import matplotlib.pyplot as plt

metrics = ["Precision", "Recall", "F1 Score", "ROC-AUC", "PR-AUC"]

plt.figure(figsize=(12, 6))

for metric in metrics:
    plt.plot(
        dt_results["Model"],
        dt_results[metric],
        marker="o",
        label=metric
    )

plt.title("Decision Tree Performance Comparison")
plt.xlabel("Maximum Tree Depth")
plt.ylabel("Metric Score")
plt.legend()
plt.grid(True)
plt.show()


# In[30]:


# Compare Decision Trees using different min_samples_split values

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

split_values = [2, 10, 50, 100]

split_results = []

for value in split_values:

    # Initialize Decision Tree with a different min_samples_split
    model = DecisionTreeClassifier(
        max_depth=10,
        min_samples_split=value,
        criterion="gini",
        class_weight="balanced",
        random_state=42
    )

    # Train the model
    model.fit(X_train, y_train)

    # Generate predictions and probabilities
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # Store evaluation metrics
    split_results.append({
        "min_samples_split": value,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1 Score": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, y_prob),
        "PR-AUC": average_precision_score(y_test, y_prob),
        "Leaves": model.get_n_leaves()
    })

# Create and display comparison DataFrame
split_results_df = pd.DataFrame(split_results)

print(split_results_df.round(4).to_string(index=False))


# In[31]:


# Compare Decision Trees using different min_samples_leaf values

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

leaf_values = [1, 5, 10, 20, 50]

leaf_results = []

for value in leaf_values:

    # Initialize Decision Tree with a different min_samples_leaf
    model = DecisionTreeClassifier(
        max_depth=10,
        min_samples_split=2,
        min_samples_leaf=value,
        criterion="gini",
        class_weight="balanced",
        random_state=42
    )

    # Train the model
    model.fit(X_train, y_train)

    # Generate predictions and probabilities
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # Store evaluation metrics
    leaf_results.append({
        "min_samples_leaf": value,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1 Score": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, y_prob),
        "PR-AUC": average_precision_score(y_test, y_prob),
        "Leaves": model.get_n_leaves()
    })

# Create and display comparison DataFrame
leaf_results_df = pd.DataFrame(leaf_results)

print(leaf_results_df.round(4).to_string(index=False))


# In[32]:


# Compare Decision Trees using different max_features values

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

feature_values = [None, 5, 10, "sqrt", "log2"]

feature_results = []

for value in feature_values:

    # Initialize Decision Tree with different max_features
    model = DecisionTreeClassifier(
        max_depth=10,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features=value,
        criterion="gini",
        class_weight="balanced",
        random_state=42
    )

    # Train the model
    model.fit(X_train, y_train)

    # Generate predictions and probabilities
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # Store evaluation metrics
    feature_results.append({
        "max_features": str(value),
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1 Score": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, y_prob),
        "PR-AUC": average_precision_score(y_test, y_prob),
        "Leaves": model.get_n_leaves()
    })

# Create and display comparison DataFrame
feature_results_df = pd.DataFrame(feature_results)

print(feature_results_df.round(4).to_string(index=False))


# In[33]:


# Compare Decision Trees using different ccp_alpha values

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

alpha_values = [0, 0.0001, 0.001, 0.01, 0.1]

alpha_results = []

for value in alpha_values:

    # Initialize Decision Tree with different pruning strengths
    model = DecisionTreeClassifier(
        max_depth=10,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features=None,
        ccp_alpha=value,
        criterion="gini",
        class_weight="balanced",
        random_state=42
    )

    # Train the model
    model.fit(X_train, y_train)

    # Generate predictions and probabilities
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # Store evaluation metrics
    alpha_results.append({
        "ccp_alpha": value,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1 Score": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, y_prob),
        "PR-AUC": average_precision_score(y_test, y_prob),
        "Leaves": model.get_n_leaves(),
        "Tree Depth": model.get_depth()
    })

# Create and display comparison DataFrame
alpha_results_df = pd.DataFrame(alpha_results)


print(alpha_results_df.round(4).to_string(index=False))


# In[34]:


# Compare ccp_alpha values using a separate validation dataset

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

# Split training data into subtraining and validation sets
X_subtrain, X_val, y_subtrain, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)

alpha_values = [0, 0.0001, 0.001, 0.01, 0.1]

validation_results = []

for value in alpha_values:

    # Initialize the Decision Tree model
    model = DecisionTreeClassifier(
        max_depth=10,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features=None,
        ccp_alpha=value,
        criterion="gini",
        class_weight="balanced",
        random_state=42
    )

    # Train using subtraining data
    model.fit(X_subtrain, y_subtrain)

    # Generate validation predictions and probabilities
    y_val_pred = model.predict(X_val)
    y_val_prob = model.predict_proba(X_val)[:, 1]

    # Store validation metrics
    validation_results.append({
        "ccp_alpha": value,
        "Accuracy": accuracy_score(y_val, y_val_pred),
        "Precision": precision_score(y_val, y_val_pred, zero_division=0),
        "Recall": recall_score(y_val, y_val_pred, zero_division=0),
        "F1 Score": f1_score(y_val, y_val_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_val, y_val_prob),
        "PR-AUC": average_precision_score(y_val, y_val_prob),
        "Leaves": model.get_n_leaves()
    })

# Display validation comparison
validation_results_df = pd.DataFrame(validation_results)

print(validation_results_df.round(4).to_string(index=False))


# In[35]:


# Store the best ccp_alpha based on validation F1-score

best_alpha = validation_results_df.loc[
    validation_results_df["F1 Score"].idxmax(),
    "ccp_alpha"
]

print("Best ccp_alpha:", best_alpha)


# In[36]:


# Train the selected Decision Tree and evaluate it on the test set

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

# Initialize the selected model
best_dt_model = DecisionTreeClassifier(
    max_depth=10,
    min_samples_split=2,
    min_samples_leaf=1,
    max_features=None,
    ccp_alpha=best_alpha,
    criterion="gini",
    class_weight="balanced",
    random_state=42
)

# Train the model on the complete training dataset
best_dt_model.fit(X_train, y_train)

# Generate test predictions and probabilities
y_test_pred_best = best_dt_model.predict(X_test)
y_test_prob_best = best_dt_model.predict_proba(X_test)[:, 1]

# Calculate evaluation metrics
print("--- Selected Decision Tree Results ---")
print("Accuracy:", accuracy_score(y_test, y_test_pred_best))
print("Precision:", precision_score(y_test, y_test_pred_best, zero_division=0))
print("Recall:", recall_score(y_test, y_test_pred_best, zero_division=0))
print("F1 Score:", f1_score(y_test, y_test_pred_best, zero_division=0))
print("ROC-AUC:", roc_auc_score(y_test, y_test_prob_best))
print("PR-AUC:", average_precision_score(y_test, y_test_prob_best))

# Display tree complexity
print("\nTree Depth:", best_dt_model.get_depth())
print("Number of Leaves:", best_dt_model.get_n_leaves())

# Display confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_test_pred_best))

# Display classification report
print("\nClassification Report:")
print(classification_report(
    y_test,
    y_test_pred_best,
    target_names=["No Claim", "Claim"],
    zero_division=0
))


# In[38]:


# Save the selected Decision Tree evaluation results to a CSV file

dt_final_results = {
    "Model": "Decision Tree",
    "max_depth": 10,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "max_features": None,
    "ccp_alpha": best_alpha,
    "Accuracy": accuracy_score(y_test, y_test_pred_best),
    "Precision": precision_score(y_test, y_test_pred_best, zero_division=0),
    "Recall": recall_score(y_test, y_test_pred_best, zero_division=0),
    "F1_Score": f1_score(y_test, y_test_pred_best, zero_division=0),
    "ROC_AUC": roc_auc_score(y_test, y_test_prob_best),
    "PR_AUC": average_precision_score(y_test, y_test_prob_best),
    "Tree_Depth": best_dt_model.get_depth(),
    "Leaves": best_dt_model.get_n_leaves()
}

# Convert results into a DataFrame
dt_results_df = pd.DataFrame([dt_final_results])

# Save results as CSV
dt_results_df.to_csv(
    "../data/processed/decision_tree_results.csv",
    index=False
)

print("Decision Tree results saved successfully!")
print(dt_results_df.round(4).to_string(index=False))


# Random Forest — Model Training

# In[39]:


# Train and evaluate a baseline Random Forest Classifier

import time
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

# Initialize the Random Forest model
rf_model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# Train the model and measure training time
start_time = time.time()

rf_model.fit(X_train, y_train)

training_time = time.time() - start_time

# Generate predictions and probabilities
y_pred_rf = rf_model.predict(X_test)
y_prob_rf = rf_model.predict_proba(X_test)[:, 1]

# Calculate evaluation metrics
print("--- Random Forest Results ---")
print("Training Time:", round(training_time, 2), "seconds")
print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print("Precision:", precision_score(y_test, y_pred_rf, zero_division=0))
print("Recall:", recall_score(y_test, y_pred_rf, zero_division=0))
print("F1 Score:", f1_score(y_test, y_pred_rf, zero_division=0))
print("ROC-AUC:", roc_auc_score(y_test, y_prob_rf))
print("PR-AUC:", average_precision_score(y_test, y_prob_rf))

# Display confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_rf))

# Display classification report
print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred_rf,
    target_names=["No Claim", "Claim"],
    zero_division=0
))


# In[40]:


# Evaluate Random Forest at different classification thresholds

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

thresholds = [0.01, 0.02, 0.03, 0.04, 0.05, 0.10, 0.20, 0.30, 0.50]

rf_threshold_results = []

for threshold in thresholds:

    # Convert probabilities into binary predictions
    y_pred_threshold = (y_prob_rf >= threshold).astype(int)

    # Store evaluation metrics
    rf_threshold_results.append({
        "Threshold": threshold,
        "Precision": precision_score(
            y_test, y_pred_threshold, zero_division=0
        ),
        "Recall": recall_score(
            y_test, y_pred_threshold, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, y_pred_threshold, zero_division=0
        )
    })

# Create and display comparison DataFrame
rf_threshold_df = pd.DataFrame(rf_threshold_results)

print(rf_threshold_df.round(4).to_string(index=False))


# In[41]:


# Select the best Random Forest threshold using validation data

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score
)

# Split training data into subtraining and validation sets
X_subtrain_rf, X_val_rf, y_subtrain_rf, y_val_rf = train_test_split(
    X_train,
    y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)

# Initialize Random Forest model
rf_val_model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# Train Random Forest on subtraining data
rf_val_model.fit(X_subtrain_rf, y_subtrain_rf)

# Generate validation probabilities
y_val_prob_rf = rf_val_model.predict_proba(X_val_rf)[:, 1]

# Define candidate thresholds
thresholds = [0.01, 0.02, 0.03, 0.04, 0.05, 0.10, 0.20, 0.30, 0.50]

rf_validation_results = []

for threshold in thresholds:

    # Generate predictions for the current threshold
    y_val_pred_rf = (y_val_prob_rf >= threshold).astype(int)

    # Store validation metrics
    rf_validation_results.append({
        "Threshold": threshold,
        "Precision": precision_score(y_val_rf, y_val_pred_rf, zero_division=0),
        "Recall": recall_score(y_val_rf, y_val_pred_rf, zero_division=0),
        "F1 Score": f1_score(y_val_rf, y_val_pred_rf, zero_division=0)
    })

# Create validation results DataFrame
rf_validation_df = pd.DataFrame(rf_validation_results)

# Display validation results
print(rf_validation_df.round(4).to_string(index=False))

# Select threshold with the highest validation F1-score
best_rf_threshold = rf_validation_df.loc[
    rf_validation_df["F1 Score"].idxmax(),
    "Threshold"
]

print("\nBest RF Threshold:", best_rf_threshold)


# In[42]:


# Train the final Random Forest model and evaluate it on the test set

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

# Initialize the final Random Forest model
best_rf_model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# Train using the complete training dataset
best_rf_model.fit(X_train, y_train)

# Generate test probabilities
y_test_prob_rf = best_rf_model.predict_proba(X_test)[:, 1]

# Apply the validation-selected threshold
y_test_pred_rf = (
    y_test_prob_rf >= best_rf_threshold
).astype(int)

# Display final evaluation metrics
print("--- Final Random Forest Results ---")
print("Threshold:", best_rf_threshold)
print("Accuracy:", accuracy_score(y_test, y_test_pred_rf))
print("Precision:", precision_score(y_test, y_test_pred_rf, zero_division=0))
print("Recall:", recall_score(y_test, y_test_pred_rf, zero_division=0))
print("F1 Score:", f1_score(y_test, y_test_pred_rf, zero_division=0))
print("ROC-AUC:", roc_auc_score(y_test, y_test_prob_rf))
print("PR-AUC:", average_precision_score(y_test, y_test_prob_rf))

# Display confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_test_pred_rf))

# Display classification report
print("\nClassification Report:")
print(classification_report(
    y_test,
    y_test_pred_rf,
    target_names=["No Claim", "Claim"],
    zero_division=0
))


# In[43]:


# Save the final Random Forest evaluation results to a CSV file

rf_final_results = {
    "Model": "Random Forest",
    "n_estimators": 100,
    "class_weight": "balanced",
    "Threshold": best_rf_threshold,
    "Accuracy": accuracy_score(y_test, y_test_pred_rf),
    "Precision": precision_score(y_test, y_test_pred_rf, zero_division=0),
    "Recall": recall_score(y_test, y_test_pred_rf, zero_division=0),
    "F1_Score": f1_score(y_test, y_test_pred_rf, zero_division=0),
    "ROC_AUC": roc_auc_score(y_test, y_test_prob_rf),
    "PR_AUC": average_precision_score(y_test, y_test_prob_rf)
}

# Convert results into a DataFrame
rf_results_df = pd.DataFrame([rf_final_results])

# Save results as CSV
rf_results_df.to_csv(
    "../data/processed/random_forest_results.csv",
    index=False
)

print("Random Forest results saved successfully!")
print(rf_results_df.round(4).to_string(index=False))


# In[44]:


# Compare Random Forest models with different numbers of trees

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)
import time

estimator_values = [50, 100, 150, 200]

rf_estimator_results = []

for value in estimator_values:

    # Initialize Random Forest with different n_estimators
    model = RandomForestClassifier(
        n_estimators=value,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    # Measure training time
    start_time = time.time()

    model.fit(X_train, y_train)

    training_time = time.time() - start_time

    # Generate predictions and probabilities
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # Store evaluation metrics
    rf_estimator_results.append({
        "n_estimators": value,
        "Training Time": round(training_time, 2),
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1 Score": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, y_prob),
        "PR-AUC": average_precision_score(y_test, y_prob)
    })

# Create and display comparison DataFrame
rf_estimator_df = pd.DataFrame(rf_estimator_results)

print(rf_estimator_df.round(4).to_string(index=False))


# In[45]:


# Compare Random Forest performance across different max_depth values.

depth_values = [10, 15, 20, None]

depth_results = []

for depth in depth_values:

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=depth,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    start_time = time.time()
    rf.fit(X_subtrain_rf, y_subtrain_rf)
    training_time = time.time() - start_time

    y_val_prob = rf.predict_proba(X_val_rf)[:, 1]
    y_val_pred = (y_val_prob >= 0.2).astype(int)

    depth_results.append({
        "max_depth": depth,
        "Training Time": round(training_time, 2),
        "Accuracy": accuracy_score(y_val_rf, y_val_pred),
        "Precision": precision_score(y_val_rf, y_val_pred),
        "Recall": recall_score(y_val_rf, y_val_pred),
        "F1 Score": f1_score(y_val_rf, y_val_pred),
        "ROC-AUC": roc_auc_score(y_val_rf, y_val_prob),
        "PR-AUC": average_precision_score(y_val_rf, y_val_prob)
    })

depth_results_df = pd.DataFrame(depth_results)

depth_results_df


# In[47]:


# Compare Random Forest performance with different min_samples_leaf values.

leaf_values = [1, 10, 50]

leaf_results = []

for leaf in leaf_values:

    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        min_samples_leaf=leaf,
        class_weight="balanced",
        random_state=42,
        n_jobs=2
    )

    start_time = time.time()
    rf.fit(X_subtrain_rf, y_subtrain_rf)
    training_time = time.time() - start_time

    y_val_prob = rf.predict_proba(X_val_rf)[:, 1]
    y_val_pred = (y_val_prob >= 0.2).astype(int)

    leaf_results.append({
        "min_samples_leaf": leaf,
        "Training Time": round(training_time, 2),
        "Accuracy": accuracy_score(y_val_rf, y_val_pred),
        "Precision": precision_score(y_val_rf, y_val_pred),
        "Recall": recall_score(y_val_rf, y_val_pred),
        "F1 Score": f1_score(y_val_rf, y_val_pred),
        "ROC-AUC": roc_auc_score(y_val_rf, y_val_prob),
        "PR-AUC": average_precision_score(y_val_rf, y_val_prob)
    })

leaf_results_df = pd.DataFrame(leaf_results)

leaf_results_df


# In[48]:


# Compare Random Forest performance with different min_samples_split values.

split_values = [2, 10, 50]

split_results = []

for split in split_values:

    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        min_samples_leaf=10,
        min_samples_split=split,
        class_weight="balanced",
        random_state=42,
        n_jobs=2
    )

    start_time = time.time()
    rf.fit(X_subtrain_rf, y_subtrain_rf)
    training_time = time.time() - start_time

    y_val_prob = rf.predict_proba(X_val_rf)[:, 1]
    y_val_pred = (y_val_prob >= 0.2).astype(int)

    split_results.append({
        "min_samples_split": split,
        "Training Time": round(training_time, 2),
        "Accuracy": accuracy_score(y_val_rf, y_val_pred),
        "Precision": precision_score(y_val_rf, y_val_pred),
        "Recall": recall_score(y_val_rf, y_val_pred),
        "F1 Score": f1_score(y_val_rf, y_val_pred),
        "ROC-AUC": roc_auc_score(y_val_rf, y_val_prob),
        "PR-AUC": average_precision_score(y_val_rf, y_val_prob)
    })

split_results_df = pd.DataFrame(split_results)

split_results_df


# In[49]:


# Save the trained baseline Random Forest model.

import joblib

model_path = r"D:\insurance\data\processed\random_forest_model.pkl"

joblib.dump(rf_model, model_path)

print("Random Forest model saved successfully!")


# In[50]:


# Load the saved Random Forest model and preprocessing objects.

import joblib

model = joblib.load(
    r"D:\insurance\data\processed\random_forest_model.pkl"
)

scaler = joblib.load(
    r"D:\insurance\data\processed\scaler.pkl"
)

encoder = joblib.load(
    r"D:\insurance\data\processed\encoder.pkl"
)

print("Model loaded successfully!")
print("Scaler loaded successfully!")
print("Encoder loaded successfully!")


# In[52]:


# Load the saved preprocessed test dataset.

import numpy as np

data = np.load(
    r"D:\insurance\data\processed\insurance_preprocessed.npz"
)

X_test_final = data["X_test"]
y_test = data["y_test"]

print("X_test shape:", X_test_final.shape)
print("y_test shape:", y_test.shape)


# In[53]:


# Predict the claim status for the first test sample.

prediction = model.predict(X_test_final[:1])

print("Predicted Class:", prediction[0])
print("Actual Class:", y_test[0])


# In[54]:


# Generate predictions for the complete test dataset.

y_pred = model.predict(X_test_final)

print("Predictions generated successfully!")
print("Total predictions:", len(y_pred))


# In[55]:


# Calculate accuracy on the complete test dataset.

from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)
print("Model Accuracy (%):", accuracy * 100)


# In[56]:


# Generate the classification report for the test predictions.

from sklearn.metrics import classification_report

print(classification_report(y_test, y_pred))


# In[57]:


# Generate the confusion matrix.

from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)

print(cm)


# In[58]:


# Visualize the confusion matrix using a heatmap.

import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Claim", "Claim"],
    yticklabels=["No Claim", "Claim"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Random Forest - Confusion Matrix")

plt.show()


# In[59]:


# Calculate and visualize ROC Curve with ROC-AUC score.

from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib.pyplot as plt

# Generate prediction probabilities
y_pred_proba = model.predict_proba(X_test_final)[:, 1]

# Calculate ROC curve values
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)

# Calculate ROC-AUC score
roc_auc = roc_auc_score(y_test, y_pred_proba)

# Plot ROC curve
plt.figure(figsize=(8, 5))

plt.plot(
    fpr,
    tpr,
    label=f"Random Forest (AUC = {roc_auc:.4f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Random Forest - ROC Curve")

plt.legend()
plt.grid()
plt.show()

# Display ROC-AUC score
print("ROC-AUC Score:", roc_auc)


# In[60]:


# Plot Precision-Recall Curve and calculate Average Precision.

from sklearn.metrics import precision_recall_curve, average_precision_score
import matplotlib.pyplot as plt

precision, recall, thresholds = precision_recall_curve(
    y_test, y_pred_proba
)

pr_auc = average_precision_score(y_test, y_pred_proba)

plt.figure(figsize=(8, 5))

plt.plot(recall, precision, label=f"Random Forest (AP = {pr_auc:.4f})")

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Random Forest - Precision-Recall Curve")
plt.legend()
plt.grid()
plt.show()

print("PR-AUC Score:", pr_auc)


# In[61]:


# Save Random Forest evaluation metrics into a CSV file.

import pandas as pd

rf_evaluation = pd.DataFrame([{
    "Model": "Random Forest",
    "Accuracy": accuracy,
    "Precision": precision_score(y_test, y_pred, zero_division=0),
    "Recall": recall_score(y_test, y_pred, zero_division=0),
    "F1_Score": f1_score(y_test, y_pred, zero_division=0),
    "ROC_AUC": roc_auc_score(y_test, y_pred_proba),
    "PR_AUC": average_precision_score(y_test, y_pred_proba)
}])

rf_evaluation.to_csv(
    r"D:\insurance\data\processed\random_forest_evaluation.csv",
    index=False
)

print("Evaluation results saved successfully!")
print(rf_evaluation.round(4))


# In[1]:


# Load evaluation results of all three models.

import pandas as pd

lr_results = pd.read_csv(
    r"D:\insurance\data\processed\logistic_regression_results.csv"
)

dt_results = pd.read_csv(
    r"D:\insurance\data\processed\decision_tree_results.csv"
)

rf_results = pd.read_csv(
    r"D:\insurance\data\processed\random_forest_evaluation.csv"
)

print("Logistic Regression:")
display(lr_results)

print("Decision Tree:")
display(dt_results)

print("Random Forest:")
display(rf_results)


# In[2]:


# Combine evaluation results of all three models.

model_comparison = pd.DataFrame([
    {
        "Model": "Logistic Regression",
        "Accuracy": 0.580135,
        "Precision": 0.071620,
        "Recall": 0.615091,
        "F1_Score": 0.128301
    },
    {
        "Model": "Decision Tree",
        "Accuracy": 0.647751,
        "Precision": 0.084173,
        "Recall": 0.608485,
        "F1_Score": 0.147888,
        "ROC_AUC": 0.687056,
        "PR_AUC": 0.120081
    },
    {
        "Model": "Random Forest",
        "Accuracy": 0.935333,
        "Precision": 0.171975,
        "Recall": 0.075308,
        "F1_Score": 0.104747,
        "ROC_AUC": 0.670331,
        "PR_AUC": 0.100734
    }
])

print(model_comparison.round(4).to_string(index=False))


# In[3]:


# Save the model comparison results.

model_comparison.to_csv(
    r"D:\insurance\data\processed\model_comparison.csv",
    index=False
)

print("Model comparison saved successfully!")


# In[ ]:


# Load the saved OneHotEncoder.

import joblib

encoder = joblib.load(
    r"D:\insurance\data\processed\encoder.pkl"
)

print("Encoder loaded successfully!")


# In[5]:


# Load the saved OneHotEncoder.

import joblib

encoder = joblib.load(
    r"D:\insurance\data\processed\encoder.pkl"
)

print("Encoder loaded successfully!")


# In[7]:


# Load the saved Random Forest model.
import joblib

model = joblib.load(
    r"D:\insurance\data\processed\random_forest_model.pkl"
)

print("Random Forest model loaded successfully!")


# In[8]:


# ============================================================
# MOTOR INSURANCE CLAIM PREDICTION
# FINAL MODEL ANALYSIS AND COMPARISON
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

# ============================================================
# 1. DEFINE FEATURE NAMES
# ============================================================

numerical_features = [
    "Exposure",
    "VehPower",
    "VehAge",
    "DrivAge",
    "BonusMalus",
    "Density"
]

categorical_features = [
    "Area",
    "VehBrand",
    "VehGas",
    "Region"
]

feature_names = (
    numerical_features +
    list(encoder.get_feature_names_out(categorical_features))
)

# ============================================================
# 2. EXTRACT RANDOM FOREST FEATURE IMPORTANCE
# ============================================================

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
).reset_index(drop=True)

print("Top 15 Important Features:")
print(feature_importance.head(15).to_string(index=False))


# ============================================================
# 3. VISUALIZE TOP 15 FEATURES
# ============================================================

top_features = feature_importance.head(15).sort_values(
    by="Importance",
    ascending=True
)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Feature Importance")
plt.ylabel("Features")
plt.title("Random Forest - Top 15 Feature Importance")

plt.tight_layout()
plt.show()


# ============================================================
# 4. SAVE FEATURE IMPORTANCE RESULTS
# ============================================================

feature_importance.to_csv(
    r"D:\insurance\data\processed\feature_importance.csv",
    index=False
)

print("Feature importance saved successfully!")


# ============================================================
# 5. VISUALIZE MODEL COMPARISON
# ============================================================

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1_Score"
]

model_comparison.plot(
    x="Model",
    y=metrics,
    kind="bar",
    figsize=(11, 6)
)

plt.title("Model Performance Comparison")
plt.xlabel("Models")
plt.ylabel("Score")
plt.xticks(rotation=0)
plt.legend(title="Metrics")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.show()


# ============================================================
# 6. SAVE FINAL MODEL COMPARISON
# ============================================================

model_comparison.to_csv(
    r"D:\insurance\data\processed\model_comparison.csv",
    index=False
)

print("Model comparison saved successfully!")


# ============================================================
# 7. FINAL EVALUATION SUMMARY
# ============================================================

print("\n========================================")
print("MOTOR INSURANCE CLAIM PREDICTION")
print("FINAL PROJECT EVALUATION")
print("========================================")

print("\nModels Evaluated:")
print("1. Logistic Regression")
print("2. Decision Tree")
print("3. Random Forest")

print("\nBest F1-Score:")
print(
    model_comparison.loc[
        model_comparison["F1_Score"].idxmax(),
        ["Model", "F1_Score"]
    ]
)

print("\nBest Recall:")
print(
    model_comparison.loc[
        model_comparison["Recall"].idxmax(),
        ["Model", "Recall"]
    ]
)

print("\nBest ROC-AUC:")
print(
    model_comparison.loc[
        model_comparison["ROC_AUC"].idxmax(),
        ["Model", "ROC_AUC"]
    ]
)

print("\n========================================")
print("MODEL ANALYSIS COMPLETED")
print("========================================")


# In[10]:


# Reload training data, retrain the selected Decision Tree, and save it.

import numpy as np
import joblib
from sklearn.tree import DecisionTreeClassifier

# Load preprocessed training data
data = np.load(
    r"D:\insurance\data\processed\insurance_preprocessed.npz"
)

X_train = data["X_train"]
y_train = data["y_train"]

# Initialize the selected Decision Tree model
best_dt_model = DecisionTreeClassifier(
    max_depth=10,
    min_samples_split=2,
    min_samples_leaf=1,
    max_features=None,
    ccp_alpha=0.0001,
    criterion="gini",
    class_weight="balanced",
    random_state=42
)

# Train the model
best_dt_model.fit(X_train, y_train)

# Save the trained model
model_path = r"D:\insurance\data\processed\decision_tree_model.pkl"

joblib.dump(best_dt_model, model_path)

print("Decision Tree trained and saved successfully!")
print("Model path:", model_path)
print("Tree Depth:", best_dt_model.get_depth())
print("Number of Leaves:", best_dt_model.get_n_leaves())

