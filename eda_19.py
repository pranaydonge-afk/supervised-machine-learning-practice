import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV,RandomizedSearchCV
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
import matplotlib.pyplot as plt

df = pd.read_csv("vehicle_mileage_tree.csv")

df = df.drop_duplicates()

X = df.drop('Mileage_km_per_litre',axis=1)
y= df['Mileage_km_per_litre']

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

model = DecisionTreeRegressor(criterion='squared_error',max_depth=4,random_state=42)
model.fit(X_train,y_train)
y_pred = model.predict(X_test)

print("MAE",mean_absolute_error(y_test,y_pred))
print("MSE",mean_squared_error(y_test,y_pred))
print("R2_Score",r2_score(y_test,y_pred))
print("RMSE",np.sqrt(mean_squared_error(y_test,y_pred)))


# Hyperparmeterr Tunning
param_grid = {
    'criterion': ['squared_error', 'poisson', 'absolute_error'],
    'max_depth': [2, 3, 4, 5, 6, None],
    'min_samples_split': [2,3,4 ,5],
    'min_samples_leaf': [1, 2, 4],
    'ccp_alpha': [0.0, 0.001, 0.01, 0.05]
}

model = DecisionTreeRegressor(random_state=42)

grid =GridSearchCV(
    estimator = model,
    param_grid=param_grid,
    cv= 5,
    scoring='neg_mean_absolute_error',
    n_jobs = 2
)

param_dist = {
    'criterion':['squared_error','poisson','absolute_error'],
    'max_depth':[2,3,4,5,6,None],
    'min_samples_split':[2,3,4,5],
    'min_samples_leaf':[1,2,4],
    'ccp_alpha':[0.0,0.001,0.01,0.5]
}

model = DecisionTreeRegressor(random_state=42)

dist = RandomizedSearchCV(
    estimator=model,
    param_distributions=param_dist,
    n_iter=50,
    cv=5,
    scoring='neg_mean_absolute_error',
    n_jobs=2,
    random_state=42
)

grid.fit(X_train,y_train)
dist.fit(X_train,y_train)

print("Best Score: ",grid.best_score_)
print("Best Cv: ",grid.best_estimator_)

print("Best Score: ",dist.best_score_)
print("Best Cv: ",dist.best_estimator_)

if grid.best_score_ > dist.best_score_:
    best_model = grid.best_estimator_
else:
    best_model = dist.best_estimator_

y_pred = best_model.predict(X_test)

print("MAE: ",mean_absolute_error(y_test,y_pred))
print("MSE: ",mean_squared_error(y_test,y_pred))
print("R2_score: ",r2_score(y_test,y_pred))
print("RMSE: ",np.sqrt(mean_squared_error(y_test,y_pred)))
print("Best parameters: ",best_model.get_params())
print("Tree Depth",best_model.get_depth)
print("Tree Leaves",best_model.get_n_leaves)
importance = best_model.feature_importances_

feature_impt = pd.DataFrame({
    'Feature':X.columns,
    'Importance':importance
})

feature_impt = feature_impt.sort_values(
    by = 'Importance',ascending=False
)

print(feature_impt)

plt.figure(figsize=(10,8))
plt.barh(
    feature_impt['Feature'],
    feature_impt['Importance']
)
plt.title("Features Importance")
plt.xlabel("Features")
plt.ylabel("Importance")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

# Decision Tree

plt.figure(figsize=(20,10))

plot_tree(
    best_model,
    max_depth=3,
    feature_names=X.columns,
    filled=True,
    rounded=True,
    fontsize=9
)

plt.title("Mileage per/km Decision Tree(Regressor)")
plt.tight_layout()
plt.show()