import pandas as pd
from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

df = pd.read_csv("insurance_data.csv")
# plt.scatter(df.age,df.bought_insurance,marker='+',color='red')
# plt.show()
X_train, X_test, y_train, y_test = train_test_split(df[['age']],df.bought_insurance,train_size=0.8)
model = LogisticRegression()
model.fit(X_train, y_train)
print(model.score(X_test,y_test))
print(model.predict_proba(X_test))
# print(model.predict(X_test))
print(model.predict_proba([[60]]),model.predict([[60]]))

import math
def sigmoid(x):
  return 1 / (1 + math.exp(-x))
def prediction_function(age):
    z = 0.042 * age - 1.53
    z= model.predict_proba([[age]])[0][1]
    y = sigmoid(z)
    if y>=0.5:
       return 1
    else:
       return 0
print("prediction:",prediction_function(60))