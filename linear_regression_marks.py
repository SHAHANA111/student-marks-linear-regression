import matplotlib
matplotlib.use("Agg")   # <-- IMPORTANT LINE (no GUI)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load dataset
df = pd.read_csv("students.csv")

# Features and target
X = df[["hours_studied"]].values
y = df["marks"].values

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)

# Visualization
plt.scatter(X_test, y_test, label="Actual Marks")
plt.scatter(X_test, y_pred, label="Predicted Marks")
plt.plot(X_test, y_pred)

plt.xlabel("Hours Studied")
plt.ylabel("Marks")
plt.title("Actual vs Predicted Marks")

plt.ylim(30, 80)  # giving customized value difference to graph axis 
plt.legend()

plt.savefig("student-marks-linear-regression/prediction_plot.png")
print("Plot saved as prediction_plot.png")
