import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

BASE=Path(__file__).resolve().parents[1]
df=pd.read_csv(BASE/'data/student_performance.csv').drop_duplicates()
X=df.drop(columns=['student_id','final_score','pass']); y_reg=df.final_score; y_clf=df['pass']
num=X.select_dtypes(include=['int64','float64']).columns.tolist(); cat=X.select_dtypes(include=['object']).columns.tolist()
pre=ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num),
('cat',Pipeline([('imp',SimpleImputer(strategy='most_frequent')),('oh',OneHotEncoder(handle_unknown='ignore'))]),cat)])
Xtr,Xte,ytr,yte=train_test_split(X,y_reg,test_size=.2,random_state=42)
reg_models={'Linear Regression':LinearRegression(),'Random Forest Regressor':RandomForestRegressor(n_estimators=300,random_state=42,n_jobs=-1)}
for name,m in reg_models.items():
    pipe=Pipeline([('preprocessor',pre),('model',m)]); pipe.fit(Xtr,ytr); p=pipe.predict(Xte)
    print(name, {'MAE':mean_absolute_error(yte,p),'RMSE':np.sqrt(mean_squared_error(yte,p)),'R2':r2_score(yte,p)})
Xtr,Xte,ytr,yte=train_test_split(X,y_clf,test_size=.2,random_state=42,stratify=y_clf)
clf_models={'Logistic Regression':LogisticRegression(max_iter=1000),'Random Forest Classifier':RandomForestClassifier(n_estimators=300,random_state=42,n_jobs=-1)}
for name,m in clf_models.items():
    pipe=Pipeline([('preprocessor',pre),('model',m)]); pipe.fit(Xtr,ytr); p=pipe.predict(Xte)
    print(name, {'Accuracy':accuracy_score(yte,p),'Precision':precision_score(yte,p),'Recall':recall_score(yte,p),'F1':f1_score(yte,p)})
best=Pipeline([('preprocessor',pre),('model',RandomForestClassifier(n_estimators=300,random_state=42,n_jobs=-1))]); best.fit(Xtr,ytr); p=best.predict(Xte)
ConfusionMatrixDisplay(confusion_matrix(yte,p),display_labels=['Fail','Pass']).plot(); plt.title('Student Pass/Fail Confusion Matrix'); plt.show()
