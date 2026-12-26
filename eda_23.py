import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split,GridSearchCV,RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score,confusion_matrix,roc_auc_score 
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("credit_card_fraud.csv")
#print(df.head())
#print(df.info())
#print(df.describe())
#print(df.isna().sum())

df = df.drop_duplicates()

X = df.drop('Class',axis=1)
y = df['Class']

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

medians = X_train.median()

X_train = X_train.fillna(medians)
X_test = X_test.fillna(medians)

model = RandomForestClassifier(n_estimators=200,
                               min_samples_split=5,
                               min_samples_leaf=2,
                               class_weight="balanced",
                               random_state=42,
                               n_jobs=-1
)

model.fit(X_train,y_train)
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:,1]

print("Accuracy:",accuracy_score(y_test,y_pred))
print("Classification Report\n",classification_report(y_test,y_pred))
print("Confusion Matrix: ",confusion_matrix(y_test,y_pred))
print("ROC_AUC_Score:",roc_auc_score(y_test,y_prob))


# Hyperparmeter Tunning
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2],
    'class_weight': ['balanced'],
    'max_features': ['sqrt', 'log2']
}

grid = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42,n_jobs=1),
    param_grid=param_grid,
    cv=5,
    scoring='f1',
    verbose=1,
    n_jobs=4
)

param_dist = {
    'n_estimators': [100, 200, 300, 400],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 3, 4],
    'max_features': ['sqrt', 'log2', None],
    'class_weight': ['balanced'],
    'bootstrap': [True, False]
}

rand = RandomizedSearchCV(
    estimator=RandomForestClassifier(random_state=42,n_jobs=1),
    param_distributions=param_dist,
    cv=5,
    n_iter=20,
    scoring='f1',
    verbose=1,
    n_jobs=4,
    random_state=42
)

grid.fit(X_train,y_train)
rand.fit(X_train,y_train)

print("Best Parameters: ",grid.best_params_)
print("Best Parameters: ",rand.best_params_)

print("Best CV: ",grid.best_score_)
print("Best CV: ",rand.best_score_)

if grid.best_score_ > rand.best_score_:
    best_model = grid.best_estimator_
else:
    best_model= rand.best_estimator_

y_pred_hp = best_model.predict(X_test)
y_prob_hp = best_model.predict_proba(X_test)[:,1]

print("Accuracy:",accuracy_score(y_test,y_pred_hp))
print("Classification Report\n",classification_report(y_test,y_pred_hp))
print("Confusion Matrix: ",confusion_matrix(y_test,y_pred_hp))
print("ROC_AUC_Score:",roc_auc_score(y_test,y_prob_hp))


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
plt.title("RandomForestclassifier Best Features")
plt.xlabel("Features")
plt.ylabel("Importances")
plt.tight_layout()
plt.show()

# Final MOdel

selected_features = feature_important.head(10)["Feature"].tolist()

X_train_Selected = X_train[selected_features]
X_test_selected = X_test[selected_features]

if grid.best_score_ > rand.best_score_:
    best_param = grid.best_params_
else:
    best_param = rand.best_params_

final_model = RandomForestClassifier(
    **best_param,
    n_jobs=-1,random_state=42
)

final_model.fit(X_train_Selected,y_train)
y_pred_selected = final_model.predict(X_test_selected)
y_prob_selected = final_model.predict_proba(X_test_selected)[:,1]

print("Accuracy:",accuracy_score(y_test,y_pred_selected))
print("Classification Report\n",classification_report(y_test,y_pred_selected))
print("Confusion Matrix: ",confusion_matrix(y_test,y_pred_selected))
print("ROC_AUC_Score:",roc_auc_score(y_test,y_prob_selected))

from sklearn.metrics import precision_recall_curve

precision, recall, thresholds = precision_recall_curve(
    y_test, y_prob_selected
)

plt.figure(figsize=(8, 5))
plt.plot(recall, precision)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.grid()
plt.show()
