import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix,classification_report,roc_auc_score


df = pd.read_csv("Titanic-dataset.csv")

df = df.drop(columns=['PassengerId','Name', 'Ticket', 'Cabin'])

#----FILLING MISSING VALUES------
df['Age'] = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
df['Family_size'] = df['SibSp']+df['Parch']+1
df['Alone'] = (df['Family_size']==1).astype(int)
df['Sex'] = df['Sex'].map({'male':0, 'female':1})

df = pd.get_dummies(df,columns=['Embarked'],drop_first = True)

df = df.drop_duplicates()

X = df.drop('Survived', axis=1)
y = df['Survived']

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LogisticRegression()

model.fit(X_train,y_train)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("Accuracy_Score",accuracy_score(y_test,y_pred))
print("Confusion_Matrix",confusion_matrix(y_test,y_pred))
print("Classification_Report")
print(classification_report(y_test,y_pred))
print("Roc_Auc_Score",roc_auc_score(y_test,y_prob))



import seaborn as sns
import matplotlib.pyplot as plt

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,4))
sns.heatmap(cm,
annot=True,
fmt='d',
cmap='Blues',
xticklabels=['Not Survived','Survived'],
yticklabels=['Not Survived','Survived'])
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.title("Titanic Confusion Matrix")
plt.tight_layout()
plt.show()

