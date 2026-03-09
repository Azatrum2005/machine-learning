import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# class SVM_classifier():
#   # initiating the hyperparameters
#   def __init__(self, learning_rate, no_of_iterations, lambda_parameter):
#     self.learning_rate = learning_rate
#     self.no_of_iterations = no_of_iterations
#     self.lambda_parameter = lambda_parameter

#   # fitting the dataset to SVM Classifier
#   def fit(self, X, Y):
#     # m  --> number of Data points --> number of rows
#     # n  --> number of input features --> number of columns
#     self.m, self.n = X.shape
#     # initiating the weight value and bias value
#     self.w = np.zeros(self.n)
#     self.b = 0
#     self.X = X
#     self.Y = Y
#     # implementing Gradient Descent algorithm for Optimization
#     for i in range(self.no_of_iterations):
#       self.update_weights()

#   # function for updating the weight and bias value
#   def update_weights(self):
#     # label encoding
#     y_label = np.where(self.Y <= 0, -1, 1)
#     # gradients ( dw, db)
#     for index, x_i in enumerate(self.X):
#       condition = y_label[index] * (np.dot(x_i, self.w) + self.b) >= 1
#       if (condition == True):
#         dw = 2 * self.lambda_parameter * self.w
#         db = 0
#       else:
#         dw = 2 * self.lambda_parameter * self.w - np.dot(x_i, y_label[index])
#         db = -y_label[index]
#       self.w = self.w - self.learning_rate * dw
#       self.b = self.b - self.learning_rate * db

#   # predict the label for a given input value
#   def predict(self, X):
#     output = np.dot(X, self.w) + self.b
#     predicted_labels = np.sign(output)
#     y_hat = np.where(predicted_labels <= -1, 0, 1)
#     return y_hat

class SVM_classifier:
    def __init__(self, kernel='linear', C=1.0, gamma=0.5, degree=3, tol=1e-3, max_iter=1000):
        self.C = C
        self.gamma = gamma
        self.degree = degree
        self.tol = tol
        self.max_iter = max_iter
        self.kernel = self.choose_kernel(kernel)

    def choose_kernel(self, kernel):
        if kernel == 'linear':
            return lambda x, y: np.dot(x, y)
        elif kernel == 'rbf':
            gamma = self.gamma
            return lambda x, y: np.exp(-gamma * np.linalg.norm(x - y) ** 2)
        elif kernel == 'poly':
            degree = self.degree
            return lambda x, y: (np.dot(x, y) + 1) ** degree
        else:
            raise ValueError("Unsupported kernel")

    def fit(self, X, y):
        m, n = X.shape
        self.X = X
        self.y = np.where(y <= 0, -1, 1)  # Convert to -1, 1
        self.alpha = np.zeros(m)
        self.b = 0

        # Precompute the full kernel matrix K[i][j] = K(X[i], X[j])
        K = np.zeros((m, m))
        for i in range(m):
            for j in range(m):
                K[i, j] = self.kernel(X[i], X[j])

        # Dual coordinate descent
        for _ in range(self.max_iter):
            for i in range(m):
                f_i = np.sum(self.alpha * self.y * K[:, i]) + self.b
                error = self.y[i] * f_i

                # Update alpha if violating KKT conditions
                if self.alpha[i] < self.C and error < 1 - self.tol:
                    self.alpha[i] += self.C * (1 - error)

                elif self.alpha[i] > 0 and error > 1 + self.tol:
                    self.alpha[i] -= self.C * (error - 1)

                # Clip alpha to [0, C]
                self.alpha[i] = max(0, min(self.alpha[i], self.C))

        # Extract support vectors
        support_mask = self.alpha > 1e-5
        self.alpha_sv = self.alpha[support_mask]
        self.X_sv = X[support_mask]
        self.y_sv = self.y[support_mask]

        # Update bias using support vectors
        self.b = 0
        for i in range(len(self.alpha_sv)):
            self.b += self.y_sv[i]
            self.b -= np.sum(self.alpha_sv * self.y_sv *
                             np.array([self.kernel(self.X_sv[i], x) for x in self.X_sv]))
        self.b /= len(self.alpha_sv)

    def project(self, X):
        result = np.zeros(len(X))
        for i, x in enumerate(X):
            s = 0
            for alpha, sv_y, sv_x in zip(self.alpha_sv, self.y_sv, self.X_sv):
                s += alpha * sv_y * self.kernel(x, sv_x)
            result[i] = s
        return result + self.b

    def predict(self, X):
        return np.where(self.project(X) >= 0, 1, 0)

  
diabetes_dataset = pd.read_csv('diabetes.csv') 
# print(diabetes_dataset.head())
# getting the statistical measures of the data
# print(diabetes_dataset.describe())
# print(diabetes_dataset['Outcome'].value_counts())
# print(diabetes_dataset.groupby('Outcome').mean())
features = diabetes_dataset.drop(columns = 'Outcome', axis=1)
target = diabetes_dataset['Outcome']

scaler = StandardScaler()
scaler.fit(features)
features = scaler.transform(features) #standardized_data
# print(features)

X_train, X_test, Y_train, Y_test = train_test_split(features,target, test_size = 0.2, random_state=2)
print(features.shape, X_train.shape, X_test.shape)
# classifier = SVM_classifier(learning_rate=0.001, no_of_iterations=10000, lambda_parameter = 0.1)
classifier = SVM_classifier(kernel="linear", C=0.1, gamma=0.7, tol=0.1, max_iter=1000)
classifier.fit(X_train, Y_train)

X_train_prediction = classifier.predict(X_train)
training_data_accuracy = accuracy_score( Y_train, X_train_prediction)
print('Accuracy score of the training data : ', training_data_accuracy)
X_test_prediction = classifier.predict(X_test)
test_data_accuracy = accuracy_score( Y_test, X_test_prediction)
print('Accuracy score of the test data : ', test_data_accuracy)
