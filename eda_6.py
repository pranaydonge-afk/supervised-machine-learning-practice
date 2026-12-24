import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
import matplotlib.pyplot as plt

df = pd.read_csv("advertising_sales_regression.csv")
df = df.drop_duplicates()

df = df.dropna(subset=['Sales_Units'])
df = pd.get_dummies(df,columns=['Region'])
df['Radio_Budget']=df['Radio_Budget'].fillna(df['Radio_Budget'].median())

X = df.drop('Sales_Units',axis=1)
y = df['Sales_Units']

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
plt.xlabel("Actual Sales Units")
plt.ylabel("Predicted Sales Units")
plt.title("Actual vs Predicted Sales")
plt.tight_layout()
plt.show()
