from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error,r2_score,mean_absolute_error
import pandas as pd
import matplotlib.pyplot as plt
from math import sqrt
import numpy as np
import plotly.express as px

#--------------------------------------------------------------------------------------------
#DATA
df = pd.read_csv("../data/processed/fortinos_clean_data.csv")
df = df[(df["Qty"] > 0) & (df["Sales"] >= 0)].copy()
df = df.sort_values(["FiscalYear", "FiscalWeek"]).reset_index(drop=True)
df["FiscalYear"] = df["FiscalYear"]  # Features #1

#print(df.head())

#--------------------------------------------------------------------------------------------
#Lag Features
df["sales_lag_1"] = df["Sales"].shift(1) #Look into data but only look 1 week behind
df["sales_lag_2"] = df["Sales"].shift(2) #Look two weeks behind
df["sales_lag_4"] = df["Sales"].shift(4) #look 4 weeks behind
df["sales_lag_52"] = df["Sales"].shift(52) #every year seasonality
#--------------------------------------------------------------------------------------------
#Rolling Averages
df["sales_roll_4"] = df["Sales"].shift(1).rolling(window=4).mean()
df["sales_roll_13"] = df["Sales"].shift(1).rolling(window=13).mean()

#--------------------------------------------------------------------------------------------
#Seasonality encoding
df["week_sin"] = np.sin((2*np.pi*df["FiscalWeek"])/(52))
df["week_cos"] = np.cos((2*np.pi*df["FiscalWeek"])/(52))
df["is_peak"] = ((df["FiscalWeek"] <= 15) | (df["FiscalWeek"] >= 45)).astype(int)
df["sales_change"] = df["Sales"].shift(1) - df["Sales"].shift(2)

#--------------------------------------------------------------------------------------------
#Cleaning data once more
df = df.dropna().reset_index(drop=True)
#print(df.head())

#--------------------------------------------------------------------------------------------
#Defining Features and Target
feature_cols = ["FiscalYear","sales_lag_1","sales_lag_2",
                "sales_lag_4","sales_lag_52","sales_roll_4",
                "sales_roll_13","week_sin","week_cos","is_peak",
                "sales_change"]
X = df[feature_cols]
y= df["Sales"]

#--------------------------------------------------------------------------------------------
#Time-Split - Deifining the data to work on
split_point = int(len(df)*0.8)

X_train = X.iloc[:split_point]
y_train = y.iloc[:split_point]
X_test = X.iloc[split_point:]
y_test = y.iloc[split_point:]

print(f"Train:{len(X_train)} rows | Test:{len(X_test)} rows for Features" )
print(f"Train:{len(y_train)} rows | Test:{len(y_test)} rows for Target" )

#--------------------------------------------------------------------------------------------
#Test case 1 - Linear Regression

model = LinearRegression()
model.fit(X_train,y_train)

predictions = model.predict(X_test)

r_squared_test = r2_score(y_test,predictions)
mse_test = mean_squared_error(y_test,predictions)

#r_squared_train = r2_score(y_train,model.predict(X_train))
#mse_train = mean_squared_error(y_train,model.predict(X_train))

print("R squared for Linear Regression:",r_squared_test)
print("Your model is off by +-",sqrt(mse_test))

#print("R squared for train data:",r_squared_train)
#print("MSE for training data",sqrt(mse_train))

print("MAE:",mean_absolute_error(y_test,predictions))

results = pd.DataFrame({"Actual":y_test.values[:10],"Predicted":predictions[:10]})
#print(results)

#--------------------------------------------------------------------------------------------
# #Residual Analysis
# residuals = y_test - predictions

# plt.scatter(predictions, residuals, alpha=0.3)
# plt.axhline(0, color="red")
# plt.xlabel("Predicted Sales")
# plt.ylabel("Residuals")
# plt.title("Residuals vs Predicted")
# plt.show()

#--------------------------------------------------------------------------------------------
# #plotting graphs
# plt.figure(figsize=(14, 5))
# plt.plot(y_test.values, label="Actual", color="blue", alpha=0.7)
# plt.plot(predictions, label="Predicted", color="red", alpha=0.7)
# plt.title("Actual vs Predicted Sales (Linear Regression)")
# plt.xlabel("Test Week Index")
# plt.ylabel("Sales")
# plt.legend()
# plt.show()

# plt.figure(figsize=(14, 3))
# plt.bar(range(len(y_test)), y_test.values - predictions, color="steelblue", alpha=0.6)
# plt.axhline(0, color="red")
# plt.title("Prediction Error Per Week (Actual - Predicted)")
# plt.xlabel("Test Week Index")
# plt.ylabel("Error")
# plt.show()

#--------------------------------------------------------------------------------------------
#Test case 2 - RandomForest Regression

forest = RandomForestRegressor()
forest.fit(X_train,y_train)

rf_preds = forest.predict(X_test)

rf_r_squared_test = r2_score(y_test,rf_preds)
rf_mse_test = mean_squared_error(y_test,rf_preds)

#rf_r_squared_train = r2_score(y_train,forest.predict(X_train))
#rf_mse_train = mean_squared_error(y_train,forest.predict(X_train))

print("R squared for test data RandomForest:",rf_r_squared_test)
print("Your model is off by +-",sqrt(rf_mse_test))

#print("R squared for train data RandomForest:",rf_r_squared_train)
#print("MSE for training data",sqrt(rf_mse_train))

print("MAE RandomForest:",mean_absolute_error(y_test,rf_preds))

results = pd.DataFrame({"Actual":y_test.values[:10],"Predicted":rf_preds[:10]})
#print(results)

#--------------------------------------------------------------------------------------------

# Historical distribution of Sales per FiscalWeek
weekly_stats = df.groupby("FiscalWeek")["Sales"].agg(
    p25=lambda x: x.quantile(0.25),
    p50="median",
    mean="mean",
    p75=lambda x: x.quantile(0.75)
)
print(weekly_stats.head(10))

#--------------------------------------------------------------------------------------------
# predicting next weeks
last_year = df["FiscalYear"].iloc[-1]
last_week = df["FiscalWeek"].iloc[-1]
print(f"Data ends at: Year {last_year}, Week {last_week}")


# Create next 9 weeks
future_weeks = []
year = last_year
week = last_week

for i in range(2):
    week += 1
    if week > 52:
        week = 1
        year += 1
    future_weeks.append({"FiscalYear": year, "FiscalWeek": week})

future_df = pd.DataFrame(future_weeks)
future_df["week_sin"] = np.sin(2 * np.pi * future_df["FiscalWeek"] / 52)
future_df["week_cos"] = np.cos(2 * np.pi * future_df["FiscalWeek"] / 52)

#print(future_df)

recent_sales = list(df["Sales"].tail(52).values)

predictions_future = []
#print(future_df)

for i in range(len(future_df)):
    row = future_df.iloc[i]
    
    feature_row = pd.DataFrame([{
        "FiscalYear":    row["FiscalYear"],
        "sales_lag_1":   recent_sales[-1],
        "sales_lag_2":   recent_sales[-2],
        "sales_lag_4":   recent_sales[-4],
        "sales_lag_52":  recent_sales[-52] if len(recent_sales) >= 52 else np.mean(recent_sales),
        "sales_roll_4":  np.mean(recent_sales[-4:]),
        "sales_roll_13": np.mean(recent_sales[-13:]),
        "week_sin":      row["week_sin"],
        "week_cos":      row["week_cos"],
        "is_peak":       1 if (row["FiscalWeek"] <= 15 or row["FiscalWeek"] >= 45) else 0,
        "sales_change":  recent_sales[-1] - recent_sales[-2]
    }])
    
    pred = forest.predict(feature_row)[0]
    predictions_future.append(pred)
    recent_sales.append(pred)
#print(predictions_future)
future_df["Predicted"] = predictions_future


# Attach historical ranges for each future week
future_df["Pessimistic"] = future_df["FiscalWeek"].map(weekly_stats["p25"])
future_df["Expected"]    = future_df["Predicted"]
future_df["Optimistic"]  = future_df["FiscalWeek"].map(weekly_stats["p75"])
future_df["Historical_Median"] = future_df["FiscalWeek"].map(weekly_stats["p50"])

print("\n=== FORECAST WITH SCENARIOS ===")
print(future_df[["FiscalYear", "FiscalWeek", "Pessimistic", "Expected", "Optimistic"]].to_string(index=False))

# Last 20 actual weeks + 8 predicted with bands
recent_actual = df["Sales"].tail(20).values
weeks_actual = range(20)
weeks_future = range(20, 28)
