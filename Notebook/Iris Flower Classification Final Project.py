import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
iris = load_iris()

# Features and Target
X = iris.data
y = iris.target

# Create DataFrame
df = pd.DataFrame(X, columns=iris.feature_names)
df["Species"] = y

# Display First 5 Records
print(df.head())

# Check Shape
print(df.shape)

# Check Missing Values
print(df.isnull().sum())

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Build Model
model = RandomForestClassifier(random_state=42)

# Train Model
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Predict New Flower
new_flower = [[5.1,3.5,1.4,0.2]]

prediction = model.predict(new_flower)

print("Predicted Species:", iris.target_names[prediction[0]])

# Confusion Matrix and Classification Metrics
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(cm)

print("\\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

# Visualize Confusion Matrix
plt.figure(figsize=(6, 4))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=iris.target_names,
    yticklabels=iris.target_names
)
plt.xlabel("Predicted Species")
plt.ylabel("Actual Species")
plt.title("Iris Flower Classification - Confusion Matrix")
plt.tight_layout()
plt.show()