from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error,r2_score
from sklearn.tree import DecisionTreeRegressor
import pandas as pd
import matplotlib.pyplot as plt
from math import sqrt
import numpy as np


#--------------------------------------------------------------------------------------------
#DATA
fortinos = pd.read_csv("../data/processed/fortinos_clean_data.csv")
fortinos_clean = fortinos[(fortinos["Qty"]>0)&(fortinos["Sales"]>=0)] #We are selecting all the values above 0
X = fortinos_clean[["FiscalYear","FiscalWeek","Qty"]] #remember to use [[]] as it is has more than 1 columns
y = fortinos_clean["Sales"] #Only one [] as only one column
#--------------------------------------------------------------------------------------------
#Quantiles - Where is the extreme data coming from?
X["Qty"].quantile([0.01,0.05,0.95,0.99])
y.quantile([0.01,0.05,0.95,0.99])
#--------------------------------------------------------------------------------------------
#Visualizing Qty
plt.boxplot(X["Qty"],vert=False)
plt.title("Qty Box Plot, dots are Outliers")
plt.show()
#Visualizing Sales
plt.boxplot(y,vert=False)
plt.title("Sales Box Plot, dots are Outliers")
plt.show()
#Visualizing Sales vs Qty
plt.scatter(X["Qty"],y,alpha=0.3)
plt.xlabel("Qty")
plt.ylabel("Sales")
plt.show()
# #--------------------------------------------------------------------------------------------
#Decision tree regressor
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=12)

tree = DecisionTreeRegressor(random_state=12)
tree.fit(X_train,y_train)

predictions = tree.predict(X_test)
r_squared = r2_score(y_test,predictions)
mse = mean_squared_error(y_test,predictions)

print("R squared:",r_squared)
print("Your model is off by +-",sqrt(mse))

results = pd.DataFrame({"Actual":y_test.values[:10],"Predicted":predictions[:10]})
print(results)

#--------------------------------------------------------------------------------------------
#Residual Analysis
residuals = y_test - predictions

plt.scatter(predictions, residuals, alpha=0.3)
plt.axhline(0, color="red")
plt.xlabel("Predicted Sales")
plt.ylabel("Residuals")
plt.title("Residuals vs Predicted")
plt.show()
#--------------------------------------------------------------------------------------------
#Trying to see if the model overfit
train_predictions = tree.predict(X_train)

train_r_squared = r2_score(y_train,train_predictions)
train_mse = mean_squared_error(y_train,train_predictions)

print("\n Checking if our model is overfitting")
print(f"Our training r2 is {train_r_squared} and our test r2 is {r_squared}")
print(f"Our training ms2 is {sqrt(train_mse)} and our test mse is {sqrt(mse)}")
#--------------------------------------------------------------------------------------------
#Testing phase for Decision tree regression

def train_report(max_depth=None,min_leaf=1,min_split=2):
    tree = DecisionTreeRegressor(random_state=12,
                                 max_depth=max_depth,
                                 min_samples_leaf=min_leaf,
                                 min_samples_split=min_split)
    tree.fit(X_train,y_train)

    predictions = tree.predict(X_test)
    r_squared = r2_score(y_test,predictions)
    mse = mean_squared_error(y_test,predictions)
    #Check if the current report overfit or underfit
    train_predictions = tree.predict(X_train)
    train_r_squared = r2_score(y_train,train_predictions)
    train_mse = mean_squared_error(y_train,train_predictions)

    print(f"max_depth={max_depth}, min_leaf={min_leaf}, min_split={min_split}")
    print("\n Checking if our model is overfitting")
    print(f"Our training r2 is {train_r_squared} and our test r2 is {r_squared}")
    print(f"Our training ms2 is {sqrt(train_mse)} and our test mse is {sqrt(mse)}")


train_report(max_depth=None,min_leaf=1,min_split=2)
train_report(max_depth=None,min_leaf=1,min_split=20)
train_report(max_depth=None,min_leaf=1,min_split=7)
train_report(max_depth=10,min_leaf=1,min_split=20)
train_report(max_depth=1)
train_report(max_depth=60,min_leaf=1,min_split=15)
train_report(max_depth=75,min_leaf=1,min_split=18)

#--------------------------------------------------------------------------------------------
train_report(max_depth=60,min_leaf=1,min_split=17)
residuals = y_test - predictions

plt.scatter(predictions, residuals, alpha=0.3)
plt.axhline(0, color="red")
plt.xlabel("Predicted Sales")
plt.ylabel("Residuals")
plt.title("Residuals vs Predicted")
plt.show()
#--------------------------------------------------------------------------------------------
#What is the Decision Tree regression relying on?
importances = pd.Series(tree.feature_importances_,index=X.columns).sort_values(ascending=False)

print(importances)
importances.plot(kind="bar", figsize=(6,4), title="Decision Tree Feature Importances")
plt.ylabel("Importance")
plt.show()
