import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
import matplotlib.pyplot as plt

df = pd.read_csv("fish_market.csv.csv")
print(df.head())

print(df.isna().sum())

df = df.drop_duplicates()

df = df.dropna(subset=['Weight'])
df['Width'] = df['Width'].fillna(df['Width'].median())
df['Height'] = df['Height'].fillna(df['Height'].median())

print(df.isna().sum())

df = pd.get_dummies(df, columns=['Species'], dtype=int)


X = df.drop('Weight', axis=1)
y = df['Weight']

X_train,X_test,y_train,y_test = train_test_split(X,y, test_size=0.2, random_state=42)

model = LinearRegression()

model.fit(X_train,y_train)
y_pred = model.predict(X_test)

print("MSE",mean_squared_error(y_test,y_pred))
print("MAE",mean_absolute_error(y_test,y_pred))
print("R_2_score", r2_score(y_test,y_pred))
print("RMSE",np.sqrt(mean_squared_error(y_test,y_pred)))

plt.scatter(y_test,y_pred,
        color='g')
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Actual vs Predicted")
plt.show()
