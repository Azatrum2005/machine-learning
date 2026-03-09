import pandas as pd
import pickle
from sklearn.datasets import load_iris
iris = load_iris()

df = pd.DataFrame(iris.data,columns=iris.feature_names)
df['target'] = iris.target
print(len(df))
# print(df.head())
# print(df[df.target==1].head())
df0 = df[:50]
df1 = df[50:100]
df2 = df[100:]

# import matplotlib.pyplot as plt
# plt.xlabel('Petal Length')
# plt.ylabel('Petal Width')
# plt.scatter(df0['petal length (cm)'], df0['petal width (cm)'],color="green",marker='+')
# plt.scatter(df1['petal length (cm)'], df1['petal width (cm)'],color="blue",marker='.')
# plt.show()

from sklearn.model_selection import train_test_split
X = df.drop(['target'], axis='columns')
y = df.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1)
from sklearn.svm import SVC
model = SVC(kernel="rbf",C=10,gamma=10)
print(model.fit(X_train, y_train))
print(model.score(X_test, y_test))
with open('SVMmodel_pickle','wb') as file:
    pickle.dump(model,file)

with open('SVMmodel_pickle','rb') as file:
    mp = pickle.load(file)
print(mp.score(X_test, y_test))