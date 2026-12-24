import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split,GridSearchCV,RandomizedSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("concrete_strength.csv")
print(df.head())
#print(df.info())
#print(df.describe())
#print(df.isna().sum())

df = df.drop_duplicates()

X = df.drop("Concrete_compressive_strength",axis = 1)
y = df['Concrete_compressive_strength']

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

model = RandomForestRegressor(
    n_estimators=300,
    n_jobs=-1,
    min_samples_leaf=3,
    random_state=42
)

model.fit(X_train,y_train)
y_pred = model.predict(X_test)

print("MSE",mean_squared_error(y_test,y_pred))
print("MAE",mean_absolute_error(y_test,y_pred))
print("R2_score",r2_score(y_test,y_pred))
print("RMSE",np.sqrt(mean_squared_error(y_test,y_pred)))


# Hyperparameter Tunning
param_grid = {
    "n_estimators": [200, 300],
    "max_depth": [None, 10, 20],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2]
}

grid = GridSearchCV(
    estimator=RandomForestRegressor(random_state=42,n_jobs=-1),
    n_jobs=-1,
    verbose=1,
    param_grid=param_grid,
    cv = 5,
    scoring='neg_mean_absolute_error',
)

param_dist = {
    "n_estimators":[100,200,300,400],
    "max_depth":[10,20,None],
    "min_samples_split":[2,5],
    "min_samples_leaf":[1,2],
    "max_features":["sqrt","log2",1.0],
    "bootstrap":[True,False]
}

dist = RandomizedSearchCV(
    estimator=RandomForestRegressor(random_state=42,n_jobs=-1),
    param_distributions=param_dist,
    n_iter=30,
    scoring="neg_mean_absolute_error",
    cv = 5,
    verbose=1,
    random_state=42,
    n_jobs=-1
)

grid.fit(X_train,y_train)
dist.fit(X_train,y_train)

print("Best Parameters: ",grid.best_params_)
print("Best CV: ", -grid.best_score_)

print("best parameters: ",dist.best_params_)
print("Best CV: ",-dist.best_score_)

if grid.best_score_ > dist.best_score_:
    best_model = grid.best_estimator_
else:
    best_model = dist.best_estimator_

y_pred1 = best_model.predict(X_test)

print("MSE",mean_squared_error(y_test,y_pred1))
print("MAE",mean_absolute_error(y_test,y_pred1))
print("R2_score",r2_score(y_test,y_pred1))
print("RMSE",np.sqrt(mean_squared_error(y_test,y_pred1)))

feature_important = pd.DataFrame({
    "Feature":X.columns,
    "Importance":best_model.feature_importances_
})

feature_important = feature_important.sort_values(
    by="Importance",ascending=False 
)

print(feature_important)

plt.figure(figsize=(10,8))

sns.barplot(
    data = feature_important,
    x= "Importance",
    y= "Feature"
)
plt.title("RandomForestRegressor Feature Important")
plt.xlabel("Features")
plt.ylabel("Importance")

plt.tight_layout()
plt.show()

selected_features = feature_important["Feature"].tolist()

X_train_selected = X_train[selected_features]
X_test_selected = X_test[selected_features]

if grid.best_score_ > dist.best_score_:
    best_params = grid.best_params_
else:
    best_params = dist.best_params_


final_model = RandomForestRegressor(
    **best_params,
    random_state=42,
    n_jobs=-1
)

final_model.fit(X_train_selected,y_train)
y_pred_selected = final_model.predict(X_test_selected)

print("MSE: ",mean_squared_error(y_test,y_pred_selected))
print("MAE: ",mean_absolute_error(y_test,y_pred_selected))
print("R2_score: ",r2_score(y_test,y_pred_selected))
print("RMSE: ",np.sqrt(mean_squared_error(y_test,y_pred_selected)))

# model coparison


print("----Base Line Model----")
print("MSE",mean_squared_error(y_test,y_pred))
print("MAE",mean_absolute_error(y_test,y_pred))
print("R2_score",r2_score(y_test,y_pred))
print("RMSE",np.sqrt(mean_squared_error(y_test,y_pred)))


print("----Tuned Model----")
print("MSE",mean_squared_error(y_test,y_pred1))
print("MAE",mean_absolute_error(y_test,y_pred1))
print("R2_score",r2_score(y_test,y_pred1))
print("RMSE",np.sqrt(mean_squared_error(y_test,y_pred1)))


print("----Final Model----")
print("MSE: ",mean_squared_error(y_test,y_pred_selected))
print("MAE: ",mean_absolute_error(y_test,y_pred_selected))
print("R2_score: ",r2_score(y_test,y_pred_selected))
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