import pandas as pd

# Load data
data = pd.read_csv("drowsiness_log.csv")

# Convert to binary (1 = drowsy, 0 = normal)
data['Actual'] = data['Score'].apply(lambda x: 1 if x >= 2 else 0)
data['Predicted'] = data['State'].apply(lambda x: 1 if x != "Normal" else 0)

# Confusion Matrix
TP = len(data[(data['Actual']==1) & (data['Predicted']==1)])
TN = len(data[(data['Actual']==0) & (data['Predicted']==0)])
FP = len(data[(data['Actual']==0) & (data['Predicted']==1)])
FN = len(data[(data['Actual']==1) & (data['Predicted']==0)])

accuracy = (TP + TN) / len(data)

print("\n----- MODEL EVALUATION -----")
print("Accuracy:", round(accuracy, 3))
print("Confusion Matrix:")
print("TP:", TP, "FP:", FP)
print("FN:", FN, "TN:", TN)