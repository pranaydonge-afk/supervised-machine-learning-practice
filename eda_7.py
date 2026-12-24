import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
import matplotlib.pyplot as plt

df = pd.read_csv("energy_consumption_regression.csv")

df = df.drop_duplicates()

df = df.dropna(subset=['Monthly_Energy_Usage_kWh'])
df = pd.get_dummies(df, columns=['Building_Type','Insulation'])
df['Area_sq_m'] = df['Area_sq_m'].fillna(df['Area_sq_m'].median())

X = df.drop('Monthly_Energy_Usage_kWh',axis=1)
y = df['Monthly_Energy_Usage_kWh']

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

model = LinearRegression()

model.fit(X_train,y_train)
y_pred = model.predict(X_test)

print("MSE",mean_squared_error(y_test,y_pred))
print("MAE",mean_absolute_error(y_test,y_pred))
print("R_2_score",r2_score(y_test,y_pred))
print("RMSE",np.sqrt(mean_squared_error(y_test,y_pred)))

plt.figure(figsize=(7, 5))
plt.scatter(y_test, y_pred, alpha=0.6)
plt.xlabel("Actual Energy Consumption (kWh)")
plt.ylabel("Predicted Energy Consumption (kWh)")
plt.title("Actual vs Predicted Energy Consumption")
plt.tight_layout()
plt.show()
