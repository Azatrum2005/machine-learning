import pandas as pd
df = pd.read_csv("salaries.csv")
print(df)
inputs = df.drop('salary_more_than_100k',axis='columns')
print(inputs)
target = df['salary_more_than_100k']
print(target)

from sklearn.preprocessing import LabelEncoder
le_company = LabelEncoder()
le_job = LabelEncoder()
le_degree = LabelEncoder()
inputs['company_n'] = le_company.fit_transform(inputs['company'])
inputs['job_n'] = le_job.fit_transform(inputs['job'])
inputs['degree_n'] = le_degree.fit_transform(inputs['degree'])
print(inputs)

inputs_n = inputs.drop(['company','job','degree'],axis='columns')
from sklearn import tree
model = tree.DecisionTreeClassifier()
print("score:",model.fit(inputs_n, target))
print(model.score(inputs_n,target))
print(model.predict([[2,1,0]]))

from sklearn.datasets import load_digits
digits = load_digits()
inputs_n=digits.data
target=digits.target
from sklearn import tree
model = tree.DecisionTreeClassifier()
model.fit(inputs_n, target)
print(model.score(inputs_n,target))
print(model.predict(digits.data[0:5]))