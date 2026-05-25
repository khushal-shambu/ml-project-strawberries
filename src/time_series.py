from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error,r2_score
import pandas as pd
import matplotlib.pyplot as plt
from math import sqrt
import numpy as np
import plotly.express as px
#--------------------------------------------------------------------------------------------
#DATA
fortinos = pd.read_csv("../data/processed/fortinos_clean_data.csv")
fortinos_clean = fortinos[(fortinos["Qty"]>0)&(fortinos["Sales"]>=0)] #We are selecting all the values above 0
X = fortinos_clean[["FiscalYear","FiscalWeek","Qty"]] #remember to use [[]] as it is has more than 1 columns
y = fortinos_clean["Sales"] #Only one [] as only one column

#--------------------------------------------------------------------------------------------
#Plotting the raw sales data according to years and weeks to see the mean and variance across years.

df = pd.read_csv("fortinos_clean_data.csv")
df = df[(df["Qty"] > 0) & (df["Sales"] >= 0)].copy()
df = df.sort_values(["FiscalYear", "FiscalWeek"]).reset_index(drop=True)


# Create a readable time label
df["Period"] = df["FiscalYear"].astype(str) + "-W" + df["FiscalWeek"].astype(str).str.zfill(2)

# Plot sales over time
fig = px.line(
    df,
    x="Period",
    y="Sales",
    title="Strawberry Sales Over Time"
)
fig.update_layout(
    template="simple_white",
    font=dict(size=14),
    width=2500,
    height=700,
    xaxis_title="Time (Year-Week)",
    yaxis_title="Sales"
)
fig.show()
#--------------------------------------------------------------------------------------------
#Plotting to check if there is a seasonality for our data.

fig = px.line(
    df,
    x="FiscalWeek",
    y="Sales",
    color=df["FiscalYear"].astype(str),
    title="Strawberry Sales by Week (Each Year Overlaid)"
)
fig.update_layout(
    template="simple_white",
    font=dict(size=14),
    width=2500,
    height=700,
    xaxis_title="Fiscal Week",
    yaxis_title="Sales",
    legend_title="Year"
)
fig.show()

#--------------------------------------------------------------------------------------------
#Plotting Rolling statistics to check stationarity for Mean and standard deviation
# Calculate rolling statistics
window = 12  # ~3 months
rolling_mean = df["Sales"].rolling(window=window).mean()
rolling_std  = df["Sales"].rolling(window=window).std()

# Plot
fig, axes = plt.subplots(2, 1, figsize=(14, 8))

# Rolling Mean
axes[0].plot(df.index, df["Sales"], alpha=0.4, label="Actual Sales")
axes[0].plot(df.index, rolling_mean, color="red", linewidth=6, label=f"Rolling Mean ({window} weeks)")
axes[0].set_title("Sales + Rolling Mean")
axes[0].set_ylabel("Sales")
axes[0].legend()

# Rolling Std
axes[1].plot(df.index, rolling_std, color="orange", linewidth=6, label=f"Rolling Std ({window} weeks)")
axes[1].set_title("Rolling Standard Deviation (Variance Check)")
axes[1].set_ylabel("Std Dev")
axes[1].legend()

plt.tight_layout()
plt.show()
#--------------------------------------------------------------------------------------------
#Plotting box plot to see YoY variance change
fig = px.box(
    df,
    x=df["FiscalYear"].astype(str),
    y="Sales",
    title="Sales Distribution by Year"
)
fig.update_layout(
    template="simple_white",
    font=dict(size=14),
    width=1500,
    height=1000,
    xaxis_title="Fiscal Year",
    yaxis_title="Sales"
)
fig.show()

#--------------------------------------------------------------------------------------------
#ADF Testing
from statsmodels.tsa.stattools import adfuller

result = adfuller(df["Sales"].dropna())

print("ADF Statistic:", result[0])
print("p-value:", result[1])

if result[1] < 0.05:
    print("Rejecting Null Hypothesis {True}")
else:
    print("Rejecting Null Hypothesis {False}")

#--------------------------------------------------------------------------------------------
#Statistical Decomposition
# Need to set a frequency — 52 weeks per year
from statsmodels.tsa.seasonal import seasonal_decompose
decomposition = seasonal_decompose(
    df["Sales"].values,
    model="additive",
    period=52
)

fig, axes = plt.subplots(4, 1, figsize=(14, 10))

axes[0].plot(decomposition.observed)
axes[0].set_title("Observed (Original)")

axes[1].plot(decomposition.trend)
axes[1].set_title("Trend")

axes[2].plot(decomposition.seasonal)
axes[2].set_title("Seasonality")

axes[3].plot(decomposition.resid)
axes[3].set_title("Residual (Noise)")

plt.tight_layout()
plt.show()

#--------------------------------------------------------------------------------------------
#Linear Regression model for Time-Split
print(df.head())
X = df[["FiscalYear","FiscalWeek","Qty"]]
y = df["Sales"]


split_point = int(len(df) * 0.8)

X_train = X.iloc[:split_point]
X_test  = X.iloc[split_point:]
y_train = y.iloc[:split_point]
y_test  = y.iloc[split_point:]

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