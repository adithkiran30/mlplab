
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer


dataset = pd.read_csv('C:\\Users\\adith\\OneDrive\\Desktop\\MLP LAB\\Sample_CS.csv')


dataset.columns = dataset.columns.str.strip()
print("Columns:", dataset.columns)


imputer = SimpleImputer(missing_values=np.nan, strategy='mean')
dataset[['Pulse', 'Calories']] = imputer.fit_transform(dataset[['Pulse', 'Calories']])


X = dataset[['Pulse', 'Calories']]
y = dataset['Sugar Level']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)


scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)
