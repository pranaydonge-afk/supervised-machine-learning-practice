import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
import matplotlib.pyplot as plt

df = pd.read_csv('house_rent_regression.csv')

df = df.drop_duplicates()

df = df.dropna(subset=['Monthly_Rent_INR'])
df['Area_sqft'] = df['Area_sqft'].fillna(df['Area_sqft'].median())
df['Bathrooms'] = df['Bathrooms'].fillna(df['Bathrooms'].median())

df = pd.get_dummies(df, columns=['City', 'Property_Type', 'Furnishing'], dtype=int)

X = df.drop('Monthly_Rent_INR', axis=1)
y = df['Monthly_Rent_INR']

X_train,X_test,y_train,y_test = train_test_split(X,y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train,y_train)
y_pred = model.predict(X_test)

print("MSE",mean_squared_error(y_test,y_pred))
print("MAE",mean_absolute_error(y_test,y_pred))
print("R_2_score",r2_score(y_test,y_pred))
print("RMSE",np.sqrt(mean_squared_error(y_test,y_pred)))

# Histogram
plt.hist(df['Monthly_Rent_INR'], bins=30, edgecolor='black')

plt.title("Distribution of Monthly Rent")
plt.xlabel("Monthly Rent")
plt.ylabel("Frequency")
plt.show()

# Boxplot
plt.boxplot(df['Monthly_Rent_INR'].dropna())

plt.title("Boxplot of Monthly Rent")
plt.ylabel("Monthly Rent")
plt.show()

