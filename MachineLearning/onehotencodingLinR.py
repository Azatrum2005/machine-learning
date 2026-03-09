import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

df = pd.read_csv("homeprices2.csv")

dummies = pd.get_dummies(df.town)
merged = pd.concat([df,dummies],axis='columns')
print(merged)
final = merged.drop(['town'], axis='columns')
final = final.drop(['west windsor'], axis='columns')
print(final)
X = final.drop('price', axis='columns')
y = final.price

model = LinearRegression()
model.fit(X,y)
print(model.score(X,y)*100)
with open('OHEmodel_pickle','wb') as file:
    pickle.dump(model,file)

with open('OHEmodel_pickle','rb') as file:
    mp = pickle.load(file)
print(mp.predict([[3400,0,0]]))