import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix,roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("employee_attrition.csv")
df = df.drop_duplicates()

df = df.dropna(subset=['Attrition'])
df['Monthly_Income_INR']=df['Monthly_Income_INR'].fillna(df['Monthly_Income_INR'].median())
df = pd.get_dummies(df,columns=['Overtime','Work_Life_Balance','Job_Role'],dtype=int)

X = df.drop('Attrition',axis=1)
y = df['Attrition']

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LogisticRegression()
model.fit(X_train,y_train)
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print(df.head())
print("Accuarsy: ",accuracy_score(y_test,y_pred))
print("Confusion_Matrix:\n ",confusion_matrix(y_test,y_pred))
print("ROC_AUC: ",roc_auc_score(y_test,y_prob))
print("Classification_Report:\n ",classification_report(y_test,y_pred))

plt.figure(figsize=(6, 5))
sns.heatmap(
    confusion_matrix(y_test, y_pred),
    annot=True, fmt='d', cmap='Blues'
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Employee Attrition Confusion Matrix")
plt.tight_layout()
plt.show()
