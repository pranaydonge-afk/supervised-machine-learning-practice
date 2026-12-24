import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.model_selection import RandomizedSearchCV, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix,roc_auc_score
import matplotlib.pyplot as plt

df = pd.read_csv("breast_cancer.csv")
df = df.drop_duplicates()

df = df.dropna(subset=['diagnosis'])
print(df.isnull().sum())

print(df['diagnosis'].value_counts())

X = df.drop('diagnosis',axis=1)
y = df['diagnosis']

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

model = DecisionTreeClassifier(criterion='gini',max_depth=4,random_state=42,)

model.fit(X_train,y_train)
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("Accuracy: ",accuracy_score(y_test,y_pred))
print("Confusion_matrix:\n",confusion_matrix(y_test,y_pred))
print("Classification_Report:\n",classification_report(y_test,y_pred))
print("ROC_AUC",roc_auc_score(y_test,y_prob))

# hyperparmater Tuning
pram_dist = {
    'criterion' : ['gini','entropy'],
    'max_depth' : [2,3,4,5,6],
    'min_samples_split' : [2,5,10],
    'min_samples_leaf' : [1,2,4],
    'ccp_alpha': [0.0, 0.0001, 0.001, 0.01, 0.05]
}

model = DecisionTreeClassifier(random_state=42)

random_search = RandomizedSearchCV(
    estimator=model,
    param_distributions=pram_dist,
    n_iter=50,
    cv=5,
    scoring='f1_macro',
    n_jobs=-1,
    random_state=42
)

param_grid = {
    'criterion': ['gini','entropy'],
    'max_depth':[2,3,4,5,6],
    'min_samples_split':[2,5,10],
    'min_samples_leaf':[1,2,4],
    'ccp_alpha':[0.0,0.001,0.01,0.5]
}

grid = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    cv=5,
    scoring="f1_macro",
    n_jobs=-1,
)


grid.fit(X_train,y_train)
random_search.fit(X_train,y_train)

print("Best Score: ",grid.best_score_)
print("Best cv: ",grid.best_estimator_)


print("Best Score: ",random_search.best_score_)
print("Best cv: ",random_search.best_estimator_)

if grid.best_score_ >= random_search.best_score_:
    best_model = grid.best_estimator_
else:
    best_model = random_search.best_estimator_

y_pred = best_model.predict(X_test)

print("Final Accuracy: ",accuracy_score(y_test,y_pred)) 
print("Confusion_matrix:\n",confusion_matrix(y_test,y_pred))
print("Classification_Report:\n",classification_report(y_test,y_pred))
print("ROC_AUC_Score: ",roc_auc_score(y_test,best_model.predict_proba(X_test)[:,1]))

# features important

importance = best_model.feature_importances_

featurer_imp = pd.DataFrame({
    'Feature':X.columns,    
    'Importance':importance
})

featurer_imp = featurer_imp.sort_values(by='Importance',ascending=False)
print(featurer_imp)

plt.figure(figsize=(10,6))

plt.barh(
    featurer_imp['Feature'],
    featurer_imp['Importance']
)
plt.title("Feature Importance")
plt.xlabel("Importance")
plt.ylabel("Features")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

# Decision Tree Plot

plt.figure(figsize=(20,10))

plot_tree(
    best_model,
    feature_names=list(X.columns),
    class_names=best_model.classes_,
    filled=True,
    rounded=True,
    fontsize=9
)

plt.title("Breast_Cancer- Decision Tree(Classification)")
plt.tight_layout()
plt.show()