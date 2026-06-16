from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error,r2_score,mean_absolute_error
import pandas as pd
import matplotlib.pyplot as plt
from math import sqrt
import numpy as np
import plotly.express as px
from datetime import date, timedelta

#--------------------------------------------------------------------------------------------
#DATA
df = pd.read_csv("../data/processed/fortinos_clean_data.csv")
#print(df.head(10))
df = df [(df["Sales"] >= 0)].copy()
df = df.sort_values(["FiscalYear", "FiscalWeek"]).reset_index(drop=True)
df["FiscalYear"] = df["FiscalYear"]# Features #1
df["FiscalWeek"] = df["FiscalWeek"].map('{:02d}'.format)
df["FiscalDate"] = df["FiscalYear"].astype(str) + df["FiscalWeek"].astype(str)
df["FiscalWeek"] = df["FiscalWeek"].astype(int)
print(df["FiscalDate"].head(10))
df["GPMargin..."] = df["GPMargin..."].fillna(0)
#print(df.head())
#--------------------------------------------------------------------------------------------
#Weather Data
fiscal_starts = {
    2018: date(2017, 1, 28),
    2019: date(2018, 1, 27),
    2020: date(2019, 1, 26),
    2021: date(2020, 2, 1),
    2022: date(2021, 1, 30),
    2023: date(2022, 1, 29),
    2024: date(2023, 1, 28),
    2025: date(2024, 1, 27),
    2026: date(2025, 2, 1),
    2027: date(2026, 1, 31),
}

def date_to_fiscal(cal_date):
    if hasattr(cal_date, 'date'):
        cal_date = cal_date.date()
    for fy in sorted(fiscal_starts.keys(), reverse=True):
        fy_start = fiscal_starts[fy]
        if cal_date >= fy_start:
            days_diff = (cal_date - fy_start).days
            week = days_diff // 7 + 1
            if 1 <= week <= 53:
                return fy, week
    return None, None

weather = pd.read_csv("../data/processed/weatherdata.csv")
weather = weather[["date", "avg_hourly_temperature"]].copy()
weather.columns = ["date", "avg_temp"]
weather["date"] = pd.to_datetime(weather["date"])
#print(weather["date"].dtype)
weather = weather.dropna(subset=["date"])

# Map daily weather to fiscal year + week
weather["FiscalYear"] = weather["date"].apply(lambda d: date_to_fiscal(d)[0])
weather["FiscalWeek"] = weather["date"].apply(lambda d: date_to_fiscal(d)[1])
weather = weather.dropna(subset=["FiscalYear", "FiscalWeek"])
weather["FiscalYear"] = weather["FiscalYear"].astype(int)
weather["FiscalWeek"] = weather["FiscalWeek"].astype(int)

# Aggregate daily → weekly average
weekly_weather = weather.groupby(["FiscalYear", "FiscalWeek"])["avg_temp"].mean().reset_index()

# Merge with sales data
df = df.merge(weekly_weather, on=["FiscalYear", "FiscalWeek"], how="left")
df["avg_temp"] = df["avg_temp"].fillna(df["avg_temp"].mean())
#rint(f"Data ends at: Year {df['FiscalYear'].iloc[-1]}, Week {df['FiscalWeek'].iloc[-1]}")
#print(f"Weather merged: {df['avg_temp'].notna().sum()} rows have temperature")
#print(f"Data ends at: Year {df['FiscalYear'].iloc[-1]}, Week {df['FiscalWeek'].iloc[-1]}")
#--------------------------------------------------------------------------------------------
# Holiday + Special Event Flags

holiday_lookup = {
    (2018, 4), (2018, 11), (2018, 17), (2018, 23), (2018, 28),
    (2018, 32), (2018, 37), (2018, 48), (2018, 49),
    (2019, 4), (2019, 9), (2019, 17), (2019, 23), (2019, 28),
    (2019, 32), (2019, 37), (2019, 48), (2019, 49),
    (2020, 4), (2020, 12), (2020, 17), (2020, 23), (2020, 28),
    (2020, 32), (2020, 37), (2020, 48), (2020, 49),
    (2021, 1), (2021, 10), (2021, 16), (2021, 22), (2021, 27),
    (2021, 31), (2021, 37), (2021, 47), (2021, 48),
    (2022, 4), (2022, 10), (2022, 17), (2022, 23), (2022, 28),
    (2022, 32), (2022, 37), (2022, 48), (2022, 49),
    (2023, 4), (2023, 11), (2023, 17), (2023, 23), (2023, 28),
    (2023, 32), (2023, 37), (2023, 48), (2023, 49),
    (2024, 4), (2024, 9), (2024, 17), (2024, 23), (2024, 28),
    (2024, 32), (2024, 37), (2024, 48), (2024, 49),
    (2025, 4), (2025, 9), (2025, 17), (2025, 23), (2025, 28),
    (2025, 32), (2025, 37), (2025, 48), (2025, 49),
    (2026, 1), (2026, 10), (2026, 16), (2026, 22), (2026, 27),
    (2026, 31), (2026, 36), (2026, 47), (2026, 48),
    (2027, 4), (2027, 9), (2027, 17), (2027, 23), (2027, 28),
    (2027, 32), (2027, 37), (2027, 48), (2027, 49),
}

special_lookup = {
    (2018, 2), (2018, 3), (2018, 12), (2018, 15), (2018, 16), (2018, 21),
    (2019, 2), (2019, 3), (2019, 10), (2019, 15), (2019, 16), (2019, 21),
    (2020, 2), (2020, 3), (2020, 13), (2020, 15), (2020, 16), (2020, 21),
    (2021, 1), (2021, 2), (2021, 10), (2021, 14), (2021, 15), (2021, 20),
    (2022, 2), (2022, 3), (2022, 12), (2022, 15), (2022, 16), (2022, 21),
    (2023, 2), (2023, 3), (2023, 11), (2023, 15), (2023, 16), (2023, 21),
    (2024, 2), (2024, 3), (2024, 9), (2024, 15), (2024, 16), (2024, 21),
    (2025, 2), (2025, 3), (2025, 12), (2025, 15), (2025, 16), (2025, 21),
    (2026, 1), (2026, 2), (2026, 10), (2026, 14), (2026, 15), (2026, 20),
    (2027, 2), (2027, 3), (2027, 9), (2027, 15), (2027, 16), (2027, 21),
}

df["is_holiday"] = df.apply(
    lambda r: 1 if (r["FiscalYear"], r["FiscalWeek"]) in holiday_lookup else 0, axis=1
)
df["is_special_event"] = df.apply(
    lambda r: 1 if (r["FiscalYear"], r["FiscalWeek"]) in special_lookup else 0, axis=1
)

#print(f"Holiday weeks flagged: {df['is_holiday'].sum()}")
#print(f"Special event weeks flagged: {df['is_special_event'].sum()}")

#print(df[["FiscalYear", "FiscalWeek", "Sales", "avg_temp", "is_holiday", "is_special_event"]].head(20))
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
#Further cleaning the data.
#we currently have 52 NaN values for Sales_lag_52 for year 2018 as we have no records for
#fiscalYear 2017
week_avg = df.groupby("FiscalWeek")["Sales"].mean()
df["sales_lag_52"] = df.apply(
    lambda r: week_avg[r["FiscalWeek"]] if pd.isna(r["sales_lag_52"]) else 
    r["sales_lag_52"], axis=1
)
#print(f"Data starts at: Year {df['FiscalYear'].iloc[0]}, Week {df['FiscalWeek'].iloc[0]}")
df = df.dropna().reset_index(drop=True)

#print(f"Data ends at: Year {df['FiscalYear'].iloc[-1]}, Week {df['FiscalWeek'].iloc[-1]}")
#--------------------------------------------------------------------------------------------
#Defining Features and Target
feature_cols = ["FiscalYear","sales_lag_1","sales_lag_2",
                "sales_lag_4","sales_lag_52","sales_roll_4",
                "sales_roll_13","week_sin","week_cos","is_peak",
                "sales_change","is_holiday","is_special_event","avg_temp"]
X = df[feature_cols]
y= df["Sales"]
avg_temp_by_week = df.groupby("FiscalWeek")["avg_temp"].mean()
#--------------------------------------------------------------------------------------------
#RandomForest Regression
train = df[df["FiscalYear"] <= 2026]
#print(train.head(10))
test = df[df["FiscalYear"] == 2027]

X_train = train[feature_cols]
#print(X_train.head(10))
y_train = train["Sales"]
X_test = test[feature_cols]
y_test = test["Sales"]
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
print(results)
#--------------------------------------------------------------------------------------------
#Test_case 1
# Predict second half of 2026
try:
    tc1 = df[df["FiscalDate"].astype(int)<=202626].copy()
    #print(tc1.tail(2)[:-1])
    #forest = RandomForestRegressor()
    weekly_stats = tc1.groupby("FiscalWeek")["Sales"].agg(
        p25=lambda x: x.quantile(0.25),
        p50="median",
        mean="mean",
        p75=lambda x: x.quantile(0.75)
    )
    #print(weekly_stats.head(10))

    last_year = tc1["FiscalYear"].iloc[-1]
    last_week = tc1["FiscalWeek"].iloc[-1]
    print(f"Data ends at: Year {last_year}, Week {last_week}")

    # Create next 9 weeks
    future_weeks = []
    year = last_year
    week = last_week

    for i in range(27):
        week += 1
        if week > 52:
            week = 1
            year += 1
        future_weeks.append({"FiscalYear": year, "FiscalWeek": week})

    future_df = pd.DataFrame(future_weeks)
    future_df["week_sin"] = np.sin(2 * np.pi * future_df["FiscalWeek"] / 52)
    future_df["week_cos"] = np.cos(2 * np.pi * future_df["FiscalWeek"] / 52)


    recent_sales = list(tc1["Sales"].tail(52).values)

    predictions_future = []
    #print(future_df)

    for i in range(len(future_df)):
        row = future_df.iloc[i]
        fy = int(row["FiscalYear"])
        fw = int(row["FiscalWeek"])

        
        feature_row = pd.DataFrame([{
            "FiscalYear":       fy,
            "sales_lag_1":      recent_sales[-1],
            "sales_lag_2":      recent_sales[-2],
            "sales_lag_4":      recent_sales[-4],
            "sales_lag_52":     recent_sales[-52] if len(recent_sales) >= 52 else np.mean(recent_sales),
            "sales_roll_4":     np.mean(recent_sales[-4:]),
            "sales_roll_13":    np.mean(recent_sales[-13:]),
            "week_sin":         row["week_sin"],
            "week_cos":         row["week_cos"],
            "is_peak":          1 if (fw <= 15 or fw >= 45) else 0,
            "sales_change":     recent_sales[-1] - recent_sales[-2],
            "is_holiday":       1 if (fy, fw) in holiday_lookup else 0,
            "is_special_event": 1 if (fy, fw) in special_lookup else 0,
            "avg_temp":         avg_temp_by_week.get(fw, tc1["avg_temp"].mean()),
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
    temp = df[df["FiscalDate"].astype(int) >= 202627].copy()
    future_df["ActualSales"] = temp["Sales"].reset_index(drop=True).copy()


    #Exporting to csv
    to_export = ["FiscalYear","FiscalWeek","ActualSales","Pessimistic","Expected","Optimistic"]
    future_df[to_export].to_csv("../output/2026secondhalf.csv",index=False)
    actual = df["Sales"].tail(16).reset_index(drop=True)
    print(actual)
    print("\n=== FORECAST WITH SCENARIOS ===")
    print(future_df[["FiscalYear", "FiscalWeek", "Pessimistic", "Expected", "Optimistic"]].to_string(index=False))

    plt.figure(figsize=(14, 5))
    #plt.plot(future_df["Pessimistic"], label="Pessimistic-Range", linestyle="--", color="grey", alpha=0.7)
    plt.plot(future_df["Expected"], label="Expected-Values", color="blue", alpha=0.7)
    #plt.plot(future_df["Optimistic"], label="Optimistic-Range", linestyle="--", color="grey", alpha=0.7)
    plt.plot(actual, label="Actual", color="red", alpha=0.7)
    plt.title("Actual vs Predicted Sales - 2027 - Actual Data that we already have")
    plt.xlabel("Weeks")
    plt.ylabel("Sales")
    plt.legend()
    plt.show()
finally:
    print(None)
#--------------------------------------------------------------------------------------------
#Test_case 2
# Test on FY2027
try:
    train = df[df["FiscalDate"].astype(int) < 202701]
    #print(train.head(10))
    test = df[df["FiscalDate"].astype(int) >=202701]

    X_train = train[feature_cols]
    #print(X_train.head(10))
    y_train = train["Sales"]
    X_test = test[feature_cols]
    y_test = test["Sales"]

    print(f"Train: {len(X_train)} rows (FY2018-2026)")
    print(f"Test: {len(X_test)} rows (FY2027)")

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

    df2 = pd.DataFrame()
    df2["actual"] = y_test.values
    df2["preds"] = rf_preds
    #print(df2.head(10))

    plt.figure(figsize=(14, 5))
    plt.plot(df2["actual"], label="Actual", color="blue", alpha=0.7)
    plt.plot(df2["preds"], label="Predicted", color="red", alpha=0.7)
    plt.title("Actual vs Predicted Sales - Tested for 2027")
    plt.xlabel("Test Week Index")
    plt.ylabel("Sales")
    plt.legend()
    plt.show()
finally:
    print(None) 

#--------------------------------------------------------------------------------------------
#Test_case 3
# Predicting Values for 2027 vs Actual Data that we already have
try:
    tc3 = df[df["FiscalYear"]<2027].copy()
    #print(tc3.head(10))

    weekly_stats = tc3.groupby("FiscalWeek")["Sales"].agg(
        p25=lambda x: x.quantile(0.25),
        p50="median",
        mean="mean",
        p75=lambda x: x.quantile(0.75)
    )
    #print(weekly_stats.head(10))

    last_year = tc3["FiscalYear"].iloc[-1]
    last_week = tc3["FiscalWeek"].iloc[-1]
    print(f"Data ends at: Year {last_year}, Week {last_week}")
    #print(f"Data ends at: Year {df['FiscalYear'].iloc[-1]}, Week {df['FiscalWeek'].iloc[-1]}")


    # df = df.dropna().reset_index(drop=True)
    # print("\nCHECK 5 - After dropna:")
    # print(f"  Rows: {len(df)}")
    # print(f"  2027 weeks: {df[df['FiscalYear']==2027]['FiscalWeek'].tolist()}")


    # Create next 9 weeks
    future_weeks = []
    year = last_year
    week = last_week

    for i in range(16):
        week += 1
        if week > 52:
            week = 1
            year += 1
        future_weeks.append({"FiscalYear": year, "FiscalWeek": week})

    future_df = pd.DataFrame(future_weeks)
    future_df["week_sin"] = np.sin(2 * np.pi * future_df["FiscalWeek"] / 52)
    future_df["week_cos"] = np.cos(2 * np.pi * future_df["FiscalWeek"] / 52)

    #print(future_df)

    recent_sales = list(tc3["Sales"].tail(52).values)

    predictions_future = []
    #print(future_df)

    for i in range(len(future_df)):
        row = future_df.iloc[i]
        fy = int(row["FiscalYear"])
        fw = int(row["FiscalWeek"])

        
        feature_row = pd.DataFrame([{
            "FiscalYear":       fy,
            "sales_lag_1":      recent_sales[-1],
            "sales_lag_2":      recent_sales[-2],
            "sales_lag_4":      recent_sales[-4],
            "sales_lag_52":     recent_sales[-52] if len(recent_sales) >= 52 else np.mean(recent_sales),
            "sales_roll_4":     np.mean(recent_sales[-4:]),
            "sales_roll_13":    np.mean(recent_sales[-13:]),
            "week_sin":         row["week_sin"],
            "week_cos":         row["week_cos"],
            "is_peak":          1 if (fw <= 15 or fw >= 45) else 0,
            "sales_change":     recent_sales[-1] - recent_sales[-2],
            "is_holiday":       1 if (fy, fw) in holiday_lookup else 0,
            "is_special_event": 1 if (fy, fw) in special_lookup else 0,
            "avg_temp":         avg_temp_by_week.get(fw, tc3["avg_temp"].mean()),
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

    #exporting csv
    temp = df[df["FiscalYear"] == 2027].copy()
    future_df["ActualSales"] = temp["Sales"].reset_index(drop=True).copy()
    to_export = ["FiscalYear","FiscalWeek","ActualSales","Pessimistic","Expected","Optimistic"]
    future_df[to_export].to_csv("../output/2027predictedvsactual.csv",index=False)


    actual = df["Sales"].tail(16).reset_index(drop=True)
    print(actual)
    print("\n=== FORECAST WITH SCENARIOS ===")
    print(future_df[["FiscalYear", "FiscalWeek", "Pessimistic", "Expected", "Optimistic"]].to_string(index=False))

    plt.figure(figsize=(14, 5))
    #plt.plot(future_df["Pessimistic"], label="Pessimistic-Range", linestyle="--", color="grey", alpha=0.7)
    plt.plot(future_df["Expected"], label="Expected-Values", color="blue", alpha=0.7)
    #plt.plot(future_df["Optimistic"], label="Optimistic-Range", linestyle="--", color="grey", alpha=0.7)
    plt.plot(actual, label="Actual", color="red", alpha=0.7)
    plt.title("Actual vs Predicted Sales - 2027 - Actual Data that we already have")
    plt.xlabel("Weeks")
    plt.ylabel("Sales")
    plt.legend()
    plt.show()
finally:
    print(None)

#--------------------------------------------------------------------------------------------
#Test_case 4
# Predicting Values for rest of 2027
try:
    tc4 = tc3.copy()

    weekly_stats = tc4.groupby("FiscalWeek")["Sales"].agg(
        p25=lambda x: x.quantile(0.25),
        p50="median",
        mean="mean",
        p75=lambda x: x.quantile(0.75)
    )
    #print(weekly_stats.head(10))

    last_year = tc4["FiscalYear"].iloc[-1]
    last_week = tc4["FiscalWeek"].iloc[-1]
    print(f"Data ends at: Year {last_year}, Week {last_week}")
    #print(f"Data ends at: Year {df['FiscalYear'].iloc[-1]}, Week {df['FiscalWeek'].iloc[-1]}")


    # df = df.dropna().reset_index(drop=True)
    # print("\nCHECK 5 - After dropna:")
    # print(f"  Rows: {len(df)}")
    # print(f"  2027 weeks: {df[df['FiscalYear']==2027]['FiscalWeek'].tolist()}")


    # Create next 9 weeks
    future_weeks = []
    year = last_year
    week = last_week

    for i in range(52):
        week += 1
        if week > 52:
            week = 1
            year += 1
        future_weeks.append({"FiscalYear": year, "FiscalWeek": week})

    future_df = pd.DataFrame(future_weeks)
    future_df["week_sin"] = np.sin(2 * np.pi * future_df["FiscalWeek"] / 52)
    future_df["week_cos"] = np.cos(2 * np.pi * future_df["FiscalWeek"] / 52)

    #print(future_df)

    recent_sales = list(tc4["Sales"].tail(52).values)

    predictions_future = []
    #print(future_df)

    for i in range(len(future_df)):
        row = future_df.iloc[i]
        fy = int(row["FiscalYear"])
        fw = int(row["FiscalWeek"])

        
        feature_row = pd.DataFrame([{
            "FiscalYear":       fy,
            "sales_lag_1":      recent_sales[-1],
            "sales_lag_2":      recent_sales[-2],
            "sales_lag_4":      recent_sales[-4],
            "sales_lag_52":     recent_sales[-52] if len(recent_sales) >= 52 else np.mean(recent_sales),
            "sales_roll_4":     np.mean(recent_sales[-4:]),
            "sales_roll_13":    np.mean(recent_sales[-13:]),
            "week_sin":         row["week_sin"],
            "week_cos":         row["week_cos"],
            "is_peak":          1 if (fw <= 15 or fw >= 45) else 0,
            "sales_change":     recent_sales[-1] - recent_sales[-2],
            "is_holiday":       1 if (fy, fw) in holiday_lookup else 0,
            "is_special_event": 1 if (fy, fw) in special_lookup else 0,
            "avg_temp":         avg_temp_by_week.get(fw, tc4["avg_temp"].mean()),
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

    #Exporting CSV
    to_export = ["FiscalYear","FiscalWeek","Pessimistic","Expected","Optimistic"]
    future_df[to_export].to_csv("../output/2027predictions.csv",index=False)
    plt.figure(figsize=(14, 5))
    plt.plot(future_df["Expected"], label="Expected-Values", color="blue", alpha=0.7)
    plt.title("Predicted Trend for 2027")
    plt.xlabel("Weeks")
    plt.ylabel("Sales")
    plt.legend()
    plt.show()
finally:
    print(None)