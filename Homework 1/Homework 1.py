import pandas as pd
import numpy as np

# read data
df = pd.read_csv("Car Fuel Efficiency dataset.csv")

# -------------------------------
# Q3. Fuel types
print("Q3. Number of fuel types:", df["fuel_type"].nunique())

# -------------------------------
# Q4. Missing values
print("Q4. Columns with missing values:", (df.isnull().sum() > 0).sum())

# -------------------------------
# Q5. Max fuel efficiency (Asia only)
print("Q5. Max fuel efficiency (Asia):", df[df["origin"] == "Asia"]["fuel_efficiency_mpg"].max())

# -------------------------------
# Q6. Median value of horsepower (before and after fillna)
median_before = df["horsepower"].median()
mode_value = df["horsepower"].mode()[0]
df["horsepower"].fillna(mode_value, inplace=True)
median_after = df["horsepower"].median()

print("Q6. Median horsepower before fillna:", median_before)
print("Q6. Most frequent horsepower (mode):", mode_value)
print("Q6. Median horsepower after fillna:", median_after)

if median_after > median_before:
    print("Q6. Answer: Yes, it increased")
elif median_after < median_before:
    print("Q6. Answer: Yes, it decreased")
else:
    print("Q6. Answer: No")

# -------------------------------
# Q7. Sum of weights (linear regression practice)
X = df[df["origin"] == "Asia"][["vehicle_weight", "model_year"]].head(7).to_numpy()
XTX = X.T @ X
XTX_inv = np.linalg.inv(XTX)

y = np.array([1100, 1300, 800, 900, 1000, 1100, 1200])
w = XTX_inv @ X.T @ y

print("Q7. Sum of elements in w:", w.sum())
