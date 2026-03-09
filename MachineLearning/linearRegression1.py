import pandas as pd
import numpy as np
from sklearn import linear_model
import pickle
# from sklearn.model_selection import train_test_split
# X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=10) 

df = pd.read_csv('homeprices.csv')
df.bedrooms = df.bedrooms.fillna(df.bedrooms.median())

reg = linear_model.LinearRegression()
reg.fit(df.drop('price',axis='columns'),df.price)
with open('model_pickle','wb') as file:
    pickle.dump(reg,file)

with open('model_pickle','rb') as file:
    mp = pickle.load(file)
print(mp.coef_ , mp.intercept_)
# print(model.score(X,y)*100)
print(mp.predict([[3000, 2, 40]]))
