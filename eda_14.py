import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.tree import DecisionTreeClassifier,plot_tree
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix,roc_auc_score
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt

df = pd.read_csv("iris.csv")
df = df.drop_duplicates()

le = LabelEncoder()

df['species']=le.fit_transform(df['species'])
X = df[['sepal length (cm)','sepal width (cm)','petal length (cm)','petal width (cm)']]
y = df['species']

X_train, X_test, y_train, y_test = train_test_split(X, y,test_size=0.2,random_state=42,stratify=y)
model = DecisionTreeClassifier(criterion='gini',max_depth=3,random_state=42)

model.fit(X_train,y_train)
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)

print("Accuracy:",accuracy_score(y_test,y_pred))
print("Classification_Report:\n ",classification_report(y_test,y_pred))
print("Confusion Matrix: ",confusion_matrix(y_test,y_pred))
print("ROC_AUC: ",roc_auc_score(y_test,y_prob,multi_class='ovr',average='macro'))

# hyperparameter tuning using GridSearchCV
param_grid = {
    'criterion': ['gini', 'entropy'],
    'max_depth': [2, 3, 4, 5, 6, 8],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'ccp_alpha': [0.0, 0.001, 0.01]
}

model = DecisionTreeClassifier(random_state=42)

grid = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    cv=5,
    scoring='f1_macro',
    n_jobs=-1
)

param_dist = {
    'criterion': ['gini','entropy'],
    'max_depth': [2,3,4,5,6],
    'min_samples_split':[2,5,10,15,20],
    'min_samples_leaf':[1,2,4],
    'ccp_alpha': [0.0,0.0001,0.001,0.01,0.5]
}

model = DecisionTreeClassifier(random_state=42)

dist = RandomizedSearchCV(
    estimator=model,
    param_distributions=param_dist,
    n_iter=50,
    cv=5,
    scoring='f1_macro',
    n_jobs=-1,
    random_state=42
)

grid.fit(X_train,y_train)
print("Best Parameters:", grid.best_params_)
print("Best CV Score:", grid.best_score_)

dist.fit(X_train,y_train)
print("Best Parameters:", dist.best_params_)
print("Best CV Score:", dist.best_score_)

if grid.best_score_ >= dist.best_score_:
    best_model = grid.best_estimator_
else:
    best_model = dist.best_estimator_

y_pred = best_model.predict(X_test)

print("Final Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))

# Features Importances

importance = best_model.feature_importances_

feature_imp = pd.DataFrame({

    "Features": X.columns,
    "Importance": importance

})

feature_imp = feature_imp.sort_values(
    by="Importance",
    ascending=False
)

print("\nBUILT-IN FEATURE IMPORTANCE")

print(feature_imp)

plt.figure(figsize=(10, 6))

plt.barh(
    feature_imp["Features"],
    feature_imp["Importance"]
)

plt.xlabel("Importance Score")
plt.ylabel("Features")

plt.title("Decision Tree Feature Importance")

plt.gca().invert_yaxis()

plt.tight_layout()
plt.show()

# Decision Tree Visualization
plt.figure(figsize=(25, 12))

plot_tree(
    best_model,
    feature_names=list(X.columns),
    class_names=list(le.classes_),
    filled=True,
    rounded=True,
    fontsize=9
)

plt.title("Iris - Decision Tree Visualization(Classification)")
plt.tight_layout()
plt.show()