from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.compose  import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
import pandas as pd

df=pd.read_csv('salary_dataset_practice.csv')

x=df.drop(columns=['salary'],axis=0)
y=df['salary']

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)


numeric_features = ['experience', 'age', 'projects_completed', 'hours_per_week']
categorical_features = ['job_role', 'education_level', 'location']

compus=ColumnTransformer(transformers=[
    ('num',StandardScaler(),numeric_features),
    ('cat',OneHotEncoder(),categorical_features)
],remainder='passthrough',verbose_feature_names_out=False)

x_train_transformed = compus.fit_transform(x_train)
x_test_transformed = compus.transform(x_test)

pipe = Pipeline(steps=[
    ('preprocessor', compus),
    ('regressor', RandomForestRegressor(random_state=42))
])


pipe.fit(x_train, y_train)

y_pred = pipe.predict(x_test)

r2 = r2_score(y_test, y_pred)
print(f'R2 Score: {r2}')