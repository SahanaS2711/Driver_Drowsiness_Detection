import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Load data
data = pd.read_csv("drowsiness_log.csv")

# Features (input)
X = data[['EAR', 'MAR', 'HeadAngle']]

# Target (output)
y = data['Score'].apply(lambda x: 1 if x >= 2 else 0)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Accuracy
accuracy = model.score(X_test, y_test)

print("\n----- ML MODEL RESULT -----")
print("ML Model Accuracy:", round(accuracy, 3))