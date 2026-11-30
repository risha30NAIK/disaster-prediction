import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

# ===========================
# Machine Learning Algorithms
# ===========================
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

# -----------------------------
# Load Dataset

#This line reads the dataset.csv file into the program. The dataset contains more than 5000 records with rainfall, river level, vibration, temperature, humidity, and disaster status.
# -----------------------------
df = pd.read_csv("dataset.csv")



# Features and Target,separate the input and output
X = df.drop("disaster", axis=1)
y = df["disaster"]

# -----------------------------
# Feature Scaling

#data preprocessing
# -----------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -----------------------------
# --->Split Dataset
#The dataset is divided into:
#80% Training Data
#20% Testing Data
#Training data is used to teach the model.
#Testing data is used to check how well it has learned.
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.20, random_state=42
)



# ===========================
# Model 1: Logistic Regression
# ===========================
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train, y_train)
lr_pred = lr_model.predict(X_test)
lr_accuracy = accuracy_score(y_test, lr_pred)
print("Logistic Regression Accuracy:", lr_accuracy * 100)

# ===========================
# Model 2: Decision Tree
# ===========================
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)
dt_pred = dt_model.predict(X_test)
dt_accuracy = accuracy_score(y_test, dt_pred)
print("Decision Tree Accuracy:", dt_accuracy * 100)

# ===========================
# Model 3: Random Forest
# ===========================
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_accuracy = accuracy_score(y_test, rf_pred)
print("Random Forest Accuracy:", rf_accuracy * 100)

# ===========================
# Model 4: Support Vector Machine
# ===========================
svm_model = SVC()
svm_model.fit(X_train, y_train)
svm_pred = svm_model.predict(X_test)
svm_accuracy = accuracy_score(y_test, svm_pred)
print("SVM Accuracy:", svm_accuracy * 100)

# ===========================
# Model 5: K-Nearest Neighbors
# ===========================
knn_model = KNeighborsClassifier()
knn_model.fit(X_train, y_train)
knn_pred = knn_model.predict(X_test)
knn_accuracy = accuracy_score(y_test, knn_pred)
print("KNN Accuracy:", knn_accuracy * 100)

# ===========================
# Select Best Model
# ===========================
accuracies = {
    "Logistic Regression": (lr_accuracy, lr_model, lr_pred),
    "Decision Tree": (dt_accuracy, dt_model, dt_pred),
    "Random Forest": (rf_accuracy, rf_model, rf_pred),
    "Support Vector Machine": (svm_accuracy, svm_model, svm_pred),
    "KNN": (knn_accuracy, knn_model, knn_pred),
}

best_model_name = max(accuracies, key=lambda name: accuracies[name][0])
best_accuracy, best_model, best_pred = accuracies[best_model_name]

print("\nBest Model:", best_model_name)
print("Best Accuracy:", best_accuracy * 100)

# ===========================
# Save Best Model
# ===========================
joblib.dump(best_model, "disaster_model.pkl")
joblib.dump(scaler, "scaler.pkl")
print("\nModel Saved Successfully!")

# ===========================
# Detailed Report (best model)
# ===========================
print("\nClassification Report for", best_model_name)
print(classification_report(y_test, best_pred))