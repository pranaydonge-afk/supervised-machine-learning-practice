import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split,RandomizedSearchCV,GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("used_car_price.csv")
print(df.head())
print(df.isna().sum())
df = df.drop_duplicates()

df = pd.get_dummies(df,columns=["fuel","seller_type","transmission","owner"],dtype=int)

X = df.drop('selling_price',axis=1)
y = df['selling_price']

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

model = RandomForestRegressor(n_estimators=300,min_samples_leaf=3,random_state=42,n_jobs=-1)

model.fit(X_train,y_train)
y_pred = model.predict(X_test)

print("MSE:", mean_squared_error(y_test,y_pred))
print("MAE:", mean_absolute_error(y_test,y_pred))
print("R2_score:",r2_score(y_test,y_pred))
print("RMSE: ",np.sqrt(mean_squared_error(y_test,y_pred)))

# Hperparameters Tunning

param_grid =({
    "n_estimators":[100,200,300,400],
    "max_depth":[None,10,20],
    "min_samples_split":[2,5,10],
    "min_samples_leaf":[1,2,3,4,5]
})

grid = GridSearchCV(
    estimator=RandomForestRegressor(random_state=42,n_jobs=-1),
    cv = 5,
    scoring='neg_mean_squared_error',
    n_jobs=-1,
    verbose=1,
    param_grid=param_grid
)

dist_rand = ({
    "n_estimators":[100,200,300,400],
    "max_depth":[None,10,20],
    "min_samples_split":[2,5,10],
    "min_samples_leaf":[1,2,3,4,5],
    "bootstrap":[True,False],
    "max_features":['sqrt','log2',1.0]
})
rand = RandomizedSearchCV(
    estimator=RandomForestRegressor(random_state=42,n_jobs=-1),
    cv=5,
    n_iter=30,
    n_jobs=-1,
    verbose=1,
    scoring='neg_mean_squared_error',
    param_distributions=dist_rand,
    random_state=42,
)

grid.fit(X_train,y_train)
rand.fit(X_train,y_train)

print("Best Parameters: ",grid.best_params_)
print("Best Parameters: ",rand.best_params_)

print("Best CV: ",-grid.best_score_)
print("Best CV: ",-rand.best_score_)

if grid.best_score_ > rand.best_score_:
    best_model = grid.best_estimator_
else:
    best_model = rand.best_estimator_


y_pred1 = best_model.predict(X_test)

print("MSE:", mean_squared_error(y_test,y_pred1))
print("MAE:", mean_absolute_error(y_test,y_pred1))
print("R2_score:",r2_score(y_test,y_pred1))
print("RMSE: ",np.sqrt(mean_squared_error(y_test,y_pred1)))


# Best Features
feature_important = pd.DataFrame({
    "Feature":X.columns,
    "Importance":best_model.feature_importances_
})

feature_important = feature_important.sort_values(ascending=False,by="Importance")
print(feature_important)

plt.figure(figsize=(10,6))

sns.barplot(
    data = feature_important,
    x= "Importance",
    y= "Feature"
)
plt.title("RandomForestRegressor Best Features")
plt.xlabel("Features")
plt.ylabel("Importances")
plt.tight_layout()
plt.show()

# Final MOdel

selected_features = feature_important.head(7)["Feature"].tolist()

X_train_Selected = X_train[selected_features]
X_test_selected = X_test[selected_features]

if grid.best_score_ > rand.best_score_:
    best_param = grid.best_params_
else:
    best_param = rand.best_params_

final_model = RandomForestRegressor(
    **best_param,
    n_jobs=-1,random_state=42
)

final_model.fit(X_train_Selected,y_train)
y_pred_selected = final_model.predict(X_test_selected)

print("MSE:", mean_squared_error(y_test,y_pred_selected))
print("MAE:", mean_absolute_error(y_test,y_pred_selected))
print("R2_score:",r2_score(y_test,y_pred_selected))
print("RMSE: ",np.sqrt(mean_squared_error(y_test,y_pred_selected)))


# Base model
print("MSE:", mean_squared_error(y_test,y_pred))
print("MAE:", mean_absolute_error(y_test,y_pred))
print("R2_score:",r2_score(y_test,y_pred))
print("RMSE: ",np.sqrt(mean_squared_error(y_test,y_pred)))


# Tunned Model
print("MSE:", mean_squared_error(y_test,y_pred1))
print("MAE:", mean_absolute_error(y_test,y_pred1))
print("R2_score:",r2_score(y_test,y_pred1))
print("RMSE: ",np.sqrt(mean_squared_error(y_test,y_pred1)))


# Final Model
print("MSE:", mean_squared_error(y_test,y_pred_selected))
print("MAE:", mean_absolute_error(y_test,y_pred_selected))
print("R2_score:",r2_score(y_test,y_pred_selected))
print("RMSE: ",np.sqrt(mean_squared_error(y_test,y_pred_selected)))


#  residual Analysis
residuals = y_test - y_pred1

plt.figure(figsize=(8,5))
sns.scatterplot(x=y_pred1, y=residuals)
plt.axhline(y=0, color='red', linestyle='--')
plt.xlabel("Predicted Values")
plt.ylabel("Residuals")
plt.title("Residual Analysis")
plt.show()

# Actual VS Predicted
plt.figure(figsize=(8,5))
plt.scatter(y_test, y_pred1)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    'r--'
)
plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Actual vs Predicted")
plt.show()