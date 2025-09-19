import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn import svm
from sklearn.metrics import accuracy_score

%matplotlib inline

dia_df = pd.read_csv("diabetes.csv")

dia_df.head()

dia_df.h
dia_df.info()

dia_df['Outcome'].value_counts()

dia_df.groupby('Outcome').mean()

sns.pairplot(dia_df, hue = "Outcome")

sns.kdeplot(data=dia_df, x="Glucose", hue="Outcome", fill=True)

corr = dia_df.corr()
corr

sns.heatmap(corr,)

X = dia_df.drop(columns = 'Outcome', axis = 1)
Y = dia_df['Outcome']

X.tail()

Y.tail()

X.shape

X_train, X_test, Y_train, Y_test = train_test_split(X,Y, test_size = 0.2, stratify=Y, random_state = 2)

Y_train.count()

Y_train.value_counts()

print(X.shape, X_train.shape, X_test.shape)

classifier = svm.SVC(kernel='linear')
classifier.fit(X_train, Y_train)

X_train_prediction = classifier.predict(X_train)
training_data_accuracy = accuracy_score(X_train_prediction, Y_train)

training_data_accuracy

X_train_prediction = classifier.predict(X_test)
training_data_accuracy = accuracy_score(X_train_prediction, Y_test)

training_data_accuracy

input_data = (5,166,72,19,175,25.8,0.587,51)
input_data_as_numpy_array = np.asarray(input_data)
input_data_reshaped = input_data_as_numpy_array.reshape(1,-1)
print(input_data_reshaped)

prediction = classifier.predict(input_data_reshaped)
print(prediction)

if(prediction[0] == 0):
  print("The person is not diabetic")
else:
  print("The person is diabetic")

for column in X.columns:
  print(column)

import pickle

fileName = "diabetes.sav"

pickle.dump(classifier, open(fileName, 'wb'))

loaded_model = pickle.load(open(fileName, 'rb'))

input_data = (5,166,72,19,175,25.8,0.587,51)
input_data_as_numpy_array = np.asarray(input_data)
input_data_reshaped = input_data_as_numpy_array.reshape(1,-1)
print(input_data_reshaped)

prediction = loaded_model.predict(input_data_reshaped)
print(prediction)

if(prediction[0] == 0):
  print("The person is not diabetic")
else:
  print("The person is diabetic")