import json
import urllib.request
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

# 1. Dynamically Define Timeframe (Past 1 year up to 7 days ago)
end_date = datetime.now() - timedelta(days=7)
start_date = end_date - timedelta(days=365)

start_str = start_date.strftime("%Y-%m-%d")
end_str = end_date.strftime("%Y-%m-%d")

# 2. Fetch Real Data from Open-Meteo Archive API (Bhubaneswar Coordinates)
latitude = 20.2961
longitude = 85.8245
url = f"https://archive-api.open-meteo.com/v1/archive?latitude={latitude}&longitude={longitude}&start_date={start_str}&end_date={end_str}&daily=temperature_2m_mean&timezone=auto"

print("Fetching real historical weather data for Bhubaneswar...")
try:
    with urllib.request.urlopen(url) as response:
        data = json.loads(response.read().decode())
    
    # Extract dates and temperatures
    dates = data["daily"]["time"]
    temperatures = data["daily"]["temperature_2m_mean"]
    
    # Create DataFrame and clean missing values
    df = pd.DataFrame({"Date": pd.to_datetime(dates), "Temperature_C": temperatures})
    df = df.dropna().reset_index(drop=True)
    df["Day_Index"] = np.arange(len(df))
    print(f"Successfully loaded {len(df)} days of historical weather data.")

except Exception as e:
    print(f"Error fetching data from API: {e}")
    exit()

# 3. Prepare Data for the Regression Model
X = df[["Day_Index"]]
y = df["Temperature_C"]

# Sequential split to maintain time chronology (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# 4. Train the Model
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Evaluate
predictions = model.predict(X_test)
mse = mean_squared_error(y_test, predictions)
print(f"Model Mean Squared Error (MSE): {mse:.2f}")

# 6. Forecast the Next 30 Days
future_indices = np.arange(len(df), len(df) + 30).reshape(-1, 1)
future_predictions = model.predict(future_indices)
future_dates = pd.date_range(start=df["Date"].iloc[-1] + timedelta(days=1), periods=30)

# 7. Visualization
plt.figure(figsize=(12, 6))
plt.plot(df["Date"], df["Temperature_C"], color="gray", alpha=0.5, label="Actual Historical Temp")
plt.plot(df["Date"].iloc[X_test.index], predictions, color="blue", linewidth=2, label="Regression Fit (Test Data)")
plt.plot(future_dates, future_predictions, color="red", linestyle="--", linewidth=2, label="30-Day Trend Forecast")

plt.title("Bhubaneswar Weather Data Analysis & Trend Prediction", fontsize=14)
plt.xlabel("Date", fontsize=12)
plt.ylabel("Mean Temperature (°C)", fontsize=12)
plt.legend()
plt.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()

# Save the plot visually so it can be viewed later or added to GitHub
plt.savefig("weather_prediction_plot.png")
print("Analysis complete. Plot saved as 'weather_prediction_plot.png'.")
plt.show()