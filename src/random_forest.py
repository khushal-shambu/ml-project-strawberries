from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error,r2_score
from sklearn.ensemble import RandomForestRegressor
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

# #--------------------------------------------------------------------------------------------
#Random Forest Regressor
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=12)

forest = RandomForestRegressor(random_state=12)
forest.fit(X_train,y_train)

predictions = forest.predict(X_test)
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

plt.boxplot(residuals,vert=False)
plt.title("Qty Box Plot, dots are Outliers")
plt.show()

plt.hist(residuals)
plt.show()
#--------------------------------------------------------------------------------------------
#Trying to see if the model overfit
train_predictions = forest.predict(X_train)

train_r_squared = r2_score(y_train,train_predictions)
train_mse = mean_squared_error(y_train,train_predictions)

print("\n Checking if our model is overfitting")
print(f"Our training r2 is {train_r_squared} and our test r2 is {r_squared}")
print(f"Our training ms2 is {sqrt(train_mse)} and our test mse is {sqrt(mse)}")
#--------------------------------------------------------------------------------------------
#Testing phase for Decision tree regression

def train_report(n_estimators=200,max_depth=None,min_leaf=1):
    tree = RandomForestRegressor(n_estimators=n_estimators
                                 ,random_state=12,
                                 max_depth=max_depth,
                                 min_samples_leaf=min_leaf,
                                 n_jobs=-1)
    tree.fit(X_train,y_train)

    predictions = tree.predict(X_test)
    r_squared = r2_score(y_test,predictions)
    mse = mean_squared_error(y_test,predictions)
    #Check if the current report overfit or underfit
    train_predictions = tree.predict(X_train)
    train_r_squared = r2_score(y_train,train_predictions)
    train_mse = mean_squared_error(y_train,train_predictions)

    print(f"max_depth={max_depth}, min_leaf={min_leaf}, n_estimators={n_estimators}")
    print("\n Checking if our model is overfitting")
    print(f"Our training r2 is {train_r_squared} and our test r2 is {r_squared}")
    print(f"Our training ms2 is {sqrt(train_mse)} and our test mse is {sqrt(mse)}")

train_report(n_estimators=100,max_depth=10)
train_report(n_estimators=100,max_depth=11)
train_report(n_estimators=100,max_depth=12)

