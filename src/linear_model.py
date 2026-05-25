from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error,r2_score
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
#Visualizing the data Qty vs Sales
x = X["Qty"]
plt.scatter(y,x)
plt.title("Qty vs Sales")
plt.show()
#--------------------------------------------------------------------------------------------
#Visualizing the data FiscalWeek vs Sales
x = X["FiscalWeek"]
plt.scatter(y,x)
plt.title("FiscalWeek vs Sales")
plt.show()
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
#--------------------------------------------------------------------------------------------
#Linear Regression
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=12)

model = LinearRegression()
model.fit(X_train,y_train)

predictions = model.predict(X_test)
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

#Result is Cases - Systematic Bias and Clustering 
#Systematic Bias - Our model is both Underpredicting big sales and Over-predicitng small sales
#Clustering - Our model is struggling as it is trying to explain multiple things such as
#Promotional vs Non-promotional weeks, Different product categories mixed together etc
#--------------------------------------------------------------------------------------------
#Log-Transforming the Target
#y_log = np.log1p(y)
#--------------------------------------------------------------------------------------------
#Linear Regression V2.0 after log transformation
# X_train, X_test, y_train_log, y_test_log = train_test_split(X,y_log,test_size=0.2,random_state=13)

# model = LinearRegression()
# model.fit(X_train,y_train_log)

# predictions_log = model.predict(X_test)
# r_squared_log = r2_score(y_test_log,predictions_log)

# print("R squared:",r_squared_log)

# results = pd.DataFrame({"Actual":y_test_log.values[:10],"Predicted":predictions_log[:10]})
# print(results)
# #--------------------------------------------------------------------------------------------
# #Residual Analysis after log transformation

# residuals_log = y_test_log - predictions_log

# plt.scatter(predictions_log, residuals_log, alpha=0.3)
# plt.axhline(0, color="red")
# plt.xlabel("Predicted Sales")
# plt.ylabel("Residuals")
# plt.title("Residuals vs Predicted")
# plt.show()

##Log charts do not improve the model, so this path is close for now.
#--------------------------------------------------------------------------------------------
##Evaluating from May - August CASE 2

data = pd.read_csv("fortinos_clean_data.csv")
fortinos_clean = data[(data["FiscalWeek"]>13)&(data["FiscalWeek"]<=28)]
X = fortinos_clean[["FiscalYear","FiscalWeek","Qty"]] #remember to use [[]] as it is has more than 1 columns
y = fortinos_clean["Sales"] #Only one [] as only one column
#Linear Regression
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=12)

forest = LinearRegression()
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

