import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV,RandomizedSearchCV
from sklearn.tree import DecisionTreeClassifier,plot_tree
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix,roc_auc_score

df = pd.read_csv('wine.csv')

df = df.drop_duplicates()

X = df.drop('wine_class',axis=1)
y = df['wine_class']

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

model = DecisionTreeClassifier(criterion='gini',max_depth=4,random_state=42)

model.fit(X_train,y_train)
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)

print("Accuracy: ",accuracy_score(y_test,y_pred))
print("Classification_Report:\n",classification_report(y_test,y_pred))
print("Confusion_Matrix",confusion_matrix(y_test,y_pred))
print("ROC_AUC",roc_auc_score(y_test,y_prob,multi_class='ovr',average='macro'))

param_grid = {
    'criterion': ['gini','entropy'],
    'max_depth': [2,4,5,6,7],
    'min_samples_split':[2,5,10],
    'min_samples_leaf':[1,2,4,5],
    'ccp_alpha' : [0.0,0.0001,0.001,0.01,0.5]
}

model = DecisionTreeClassifier(random_state=42)

grid = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    cv = 5,
    scoring='f1_macro',
    n_jobs=-1
)

param_dist = {
    'criterion':['gini','entropy'],
    'max_depth':[2,4,5,6,7],
    'min_samples_split':[2,5,10],
    'min_samples_leaf':[1,2,4,5],
    'ccp_alpha':[0.0,0.0001,0.001,0.01,0.5]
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
dist.fit(X_train,y_train)

print("Best Score",grid.best_score_)
print("Best CV",grid.best_estimator_)

print("Best Score",dist.best_score_)
print("Best CV",dist.best_estimator_)

if grid.best_score_ > dist.best_score_:
    best_model = grid.best_estimator_
else:
    best_model = dist.best_estimator_

y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)

print("Final Accurasy: ", accuracy_score(y_test,y_pred))
print("Confusion Matrix\n",confusion_matrix(y_test,y_pred))
print("ROC_AUC: ",roc_auc_score(y_test,y_prob,multi_class='ovr',average='macro'))
print("Classification Report\n",classification_report(y_test,y_pred))


importance = best_model.feature_importances_

feature_imp = pd.DataFrame({
    'Feature': X.columns,
    'Importance': importance
})

feature_imp = feature_imp.sort_values(
    by='Importance', ascending=False
)
print(feature_imp)

plt.figure(figsize=(10,8))

plt.barh(
    feature_imp['Feature'],
    feature_imp['Importance']
)

plt.title("Feature Importance")
plt.xlabel("Importance")
plt.ylabel("Features")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

# Decision Tree

plt.figure(figsize=(20,10))

plot_tree(
    best_model,
    feature_names=X.columns,
    filled=True,
    rounded=True,
    fontsize=9
)

plt.title("Wine_Class-Decision Tree(Classification)")