import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("Titanic-Dataset.csv")

# Keep only needed columns
data = data[['Pclass', 'Sex', 'Age', 'Fare', 'Survived']]

# Remove rows with missing values
data = data.dropna()

# Convert male/female into numbers
data['Sex'] = data['Sex'].map({'male': 0, 'female': 1})

# Features and target
X = data[['Pclass', 'Sex', 'Age', 'Fare']]
y = data['Survived']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Titanic Survival Prediction Accuracy:", accuracy)