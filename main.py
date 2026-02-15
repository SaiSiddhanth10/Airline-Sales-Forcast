import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

import statsmodels.api as sm
from sklearn.metrics import mean_absolute_error, mean_squared_error
from pmdarima import auto_arima

# Load and preprocess data
df = pd.read_csv('Airlines.csv')
df['date'] = pd.to_datetime(df['date'], errors='coerce')
df['date'] = df['date'].apply(lambda x: x.replace(year=x.year - 100) if x.year > 2024 else x)
df.set_index('date', inplace=True)
df.dropna(subset=['airlines_ticket'], inplace=True)

# Plot historical data
plt.figure(figsize=(12,5))
plt.plot(df['airlines_ticket'], label='Airline Ticket Sales')
plt.title('Airline Ticket Sales Over Time')
plt.grid()
plt.legend()
plt.show()

# Train-Test Split: Last 12 months for testing
train = df.iloc[:-12]
test = df.iloc[-12:]

print(f"Train shape: {train.shape}, Test shape: {test.shape}")

# Manual Grid Search for ARIMA parameters
p_values = range(0, 4)
d_values = [0, 1, 2]
q_values = range(0, 4)

results = []

for p in p_values:
    for d in d_values:
        for q in q_values:
            try:
                model = sm.tsa.ARIMA(train['airlines_ticket'], order=(p,d,q))
                fitted_model = model.fit()
                results.append({
                    'order': (p,d,q),
                    'AIC': fitted_model.aic
                })
            except:
                continue

results_df = pd.DataFrame(results)
print("\nManual Grid Search Results (sorted by AIC):")
print(results_df.sort_values('AIC').head())

# auto_arima for parameter selection
stepwise_model = auto_arima(train['airlines_ticket'],
                            start_p=0, max_p=3,
                            start_q=0, max_q=3,
                            start_d=0, max_d=2,
                            seasonal=False,
                            stepwise=False,
                            trace=True,
                            suppress_warnings=True,
                            error_action='ignore')

print("\nBest model from auto_arima:", stepwise_model.order)

# Compare manual and auto_arima models on test set
manual_model = sm.tsa.ARIMA(train['airlines_ticket'], order=(3,1,3))
manual_fitted = manual_model.fit()
manual_forecast = manual_fitted.forecast(steps=12)

auto_model = sm.tsa.ARIMA(train['airlines_ticket'], order=(2,1,2))
auto_fitted = auto_model.fit()
auto_forecast = auto_fitted.forecast(steps=12)

actual = test['airlines_ticket'].values

mae_manual = mean_absolute_error(actual, manual_forecast)
rmse_manual = np.sqrt(mean_squared_error(actual, manual_forecast))

mae_auto = mean_absolute_error(actual, auto_forecast)
rmse_auto = np.sqrt(mean_squared_error(actual, auto_forecast))

print("\nManual Grid Search Model (3,1,3) Performance:")
print(f"MAE: {mae_manual:.2f}, RMSE: {rmse_manual:.2f}")

print("\nauto_arima Model (2,1,2) Performance:")
print(f"MAE: {mae_auto:.2f}, RMSE: {rmse_auto:.2f}")

plt.figure(figsize=(12,5))
plt.plot(train['airlines_ticket'], label='Training Data')
plt.plot(test.index, actual, label='Actual Test Data', color='blue')
plt.plot(test.index, manual_forecast, label='Manual Forecast (3,1,3)', color='green')
plt.plot(test.index, auto_forecast, label='Auto Forecast (2,1,2)', color='red')
plt.title('Model Forecast Comparison on Test Set (Last 12 Months)')
plt.grid()
plt.legend()
plt.show()

# Final model training and forecasting
final_model = sm.tsa.ARIMA(df['airlines_ticket'], order=(2,1,2))
final_fitted = final_model.fit()

forecast_36 = final_fitted.forecast(steps=36)

future_dates = pd.date_range(df.index[-1] + pd.DateOffset(months=1), periods=36, freq='MS')

plt.figure(figsize=(12,5))
plt.plot(df['airlines_ticket'], label='Historical Data')
plt.plot(future_dates, forecast_36, color='red', label='36-Month Forecast')
plt.title('Airline Ticket Sales Forecast - Next 36 Months')
plt.grid()
plt.legend()
plt.show()
