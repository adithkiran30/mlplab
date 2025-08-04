import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

file_path = r"C:\Users\adith\OneDrive\Desktop\MLP LAB\Titanic.csv"

data = pd.read_csv(file_path)
x = data.drop(["Survived"], axis=1)
y = data["Survived"]

x.drop(["Name", "Ticket", "Cabin"], axis=1, inplace=True)
x['Age'] = x['Age'].fillna(x['Age'].mean())
x['Embarked'] = x['Embarked'].fillna(x['Embarked'].mode()[0])

x = pd.get_dummies(x, columns=['Sex', 'Embarked'], prefix=['Sex', 'Embarked'], drop_first=True)

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size= 0.2, random_state=0)

std = StandardScaler()
x_train = std.fit_transform(x_train)
x_test = std.transform(x_test)

print("X_train: \n", x_train)
print("\nX_test: \n", x_test)
print("\ny_train: \n", y_train)
print("\ny_test: \n", y_test)

