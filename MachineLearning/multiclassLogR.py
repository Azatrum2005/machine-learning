from sklearn.datasets import load_digits
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
model = LogisticRegression(max_iter=2000)
from sklearn.model_selection import train_test_split
import numpy as np

digits = load_digits()
# dir(digits)
X_train, X_test, y_train, y_test = train_test_split(digits.data,digits.target, test_size=0.1)
print(X_test[0])
print(y_test[0])
model.fit(X_train, y_train)
print(model.score(X_test, y_test))
print(model.predict_proba(np.array([[0*x for x in range(64)]])))
print(model.predict(np.array([[0*x for x in range(64)]])))

from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test,model.predict(X_test) )
print(cm)

plt.plot(X_test[0])
plt.show()