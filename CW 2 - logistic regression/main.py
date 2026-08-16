
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

titanicDF = pd.read_csv("titanic.csv")
titanicDF = titanicDF.drop(["Name","Fare"], axis = 1)
print(titanicDF.head())

leGender = LabelEncoder()
titanicDF["Sex"] = leGender.fit_transform(titanicDF["Sex"])
print(titanicDF.head())

# - splitting the data set between training and testing
X = titanicDF[["Pclass", "Sex", "Age", "Siblings/Spouses Aboard", "Parents/Children Aboard"]] # features
y = titanicDF["Survived"] # target

Xtrain, Xtest, ytrain, ytest = train_test_split(X, y, test_size = 0.2, random_state = 42)

lr_model = LogisticRegression()
lr_model.fit(Xtrain, ytrain)

y_predict = lr_model.predict(Xtest)

print(accuracy_score(ytest, y_predict))