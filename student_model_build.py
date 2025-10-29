# ===============================
# Student Performance Prediction System - Model Building
# ===============================

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import joblib

# ===============================
# 1. Create  Dataset
# ===============================
# Features: study_hours, attendance, parental_education, gender
# Target: exam_score

np.random.seed(42)
data = {
    'study_hours': np.random.randint(1, 10, 50),
    'attendance': np.random.randint(60, 100, 50),
    'parental_education': np.random.choice(['High School', 'Graduate', 'Postgraduate'], 50),
    'gender': np.random.choice(['Male', 'Female'], 50),
}

df = pd.DataFrame(data)

# Map categorical features to numeric for model input
df['parental_education'] = df['parental_education'].map({'High School': 1, 'Graduate': 2, 'Postgraduate': 3})
df['gender'] = df['gender'].map({'Male': 0, 'Female': 1})

# Generate target (exam_score) with some relationship + random noise
df['exam_score'] = (
    (df['study_hours'] * 5)
    + (df['attendance'] * 0.3)
    + (df['parental_education'] * 3)
    + (df['gender'] * 2)
    + np.random.normal(0, 5, 50)
).round(2)

# ===============================
# 2. Exploratory Data Analysis
# ===============================
print("\nDataset Preview:\n", df.head())
print("\nSummary Statistics:\n", df.describe())

# Correlation heatmap
plt.figure(figsize=(6, 4))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Feature Correlation Heatmap')
plt.tight_layout()
plt.savefig('student_score_distribution.png')
plt.close()

# ===============================
# 3. Model Building
# ===============================
X = df[['study_hours', 'attendance', 'parental_education', 'gender']]
y = df['exam_score']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# ===============================
# 4. Model Evaluation
# ===============================
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"\nModel Performance:")
print(f"Mean Squared Error: {mse:.2f}")
print(f"R² Score: {r2:.2f}")

# ===============================
# 5. Save Model
# ===============================
joblib.dump(model, 'student_model.pkl')
print("\n✅ Model saved successfully as 'student_model.pkl'")
print("✅ Visualization saved as 'student_score_distribution.png'")
