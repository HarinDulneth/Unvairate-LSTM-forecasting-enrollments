import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.callbacks import ModelCheckpoint  # type: ignore
from tensorflow.keras.models import Sequential, load_model  # type: ignore
from tensorflow.keras.layers import Dense, LSTM  # type: ignore
from tensorflow.keras.optimizers import Adam  # type: ignore

# Load the data
df = pd.read_csv("ISU Enrollment.csv")

# Preprocess the data: create a datetime index using Year and Semester mapping
df["Date"] = pd.to_datetime(
    df["Year"].astype(str) + "-" + df["Semester"].map({
        "Spring": "01", 
        "Summer": "07", 
        "Fall": "10"
    }),
    format="%Y-%m"
)
df.set_index("Date", inplace=True)
df.sort_index(inplace=True)
df = df["Total"].dropna()

# Normalize the data
scaler = MinMaxScaler(feature_range=(0, 1))
data_scaled = scaler.fit_transform(df.values.reshape(-1, 1))

# Create sequences for LSTM input
def create_sequences(data, time_steps):
    X, y = [], []
    for i in range(len(data) - time_steps):
        X.append(data[i:i+time_steps, :])
        y.append(data[i+time_steps, 0])
    return np.array(X), np.array(y)

time_steps = 3
X, y = create_sequences(data_scaled, time_steps)

# Reshape X for LSTM input (samples, time steps, features)
X = X.reshape(X.shape[0], X.shape[1], 1)

# Split into training and testing sets
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# Build the LSTM model
model = Sequential([
    LSTM(50, activation="tanh", return_sequences=True, input_shape=(time_steps, 1), dropout=0.2),
    LSTM(50, activation="tanh", dropout=0.2),
    Dense(1)
])

cp = ModelCheckpoint("bestModel.keras", monitor='val_loss', save_best_only=True, mode='min', verbose=1)
model.compile(optimizer=Adam(learning_rate=0.01), loss="mse", metrics=["mse", "mae"])

# Train the model
history = model.fit(X_train, y_train, epochs=50, batch_size=32, validation_data=(X_test, y_test), verbose=2, callbacks=[cp])
model = load_model("bestModel.keras")

# Plot training and validation loss
plt.figure(figsize=(12, 6))
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("Model Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.show()

# Predict on training and test sets
predicted_train = model.predict(X_train, verbose=2)
predicted_test = model.predict(X_test, verbose=2)

# Reverse normalization
predicted_train = scaler.inverse_transform(predicted_train)
predicted_test = scaler.inverse_transform(predicted_test)
y_train_actual = scaler.inverse_transform(y_train.reshape(-1, 1))
y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1))

# Plot the predictions vs actual train values
plt.figure(figsize=(12, 6))
plt.plot(y_train_actual, label="Actual_train")
plt.plot(predicted_train, label="Predicted_train")
plt.title("LSTM Predictions vs Actual Values for Train Data")
plt.legend()
plt.show()

# Plot the predictions vs actual test values
plt.figure(figsize=(12, 6))
plt.plot(y_test_actual, label="Actual_test")
plt.plot(predicted_test, label="Predicted_test")
plt.title("LSTM Predictions vs Actual Values for Test Data")
plt.legend()
plt.show()

# Forecast future values
n_forecast = 36
last_sequence = data_scaled[-time_steps:]
future_predictions = []

for _ in range(n_forecast):
    prediction = model.predict(last_sequence.reshape(1, time_steps, 1), verbose=2)
    future_predictions.append(prediction[0, 0])
    last_sequence = np.append(last_sequence[1:], prediction)

# Reverse scale the predictions
future_predictions = scaler.inverse_transform(np.array(future_predictions).reshape(-1, 1))

# Generate correct semester dates for forecast
last_date = df.index[-1]
forecast_dates = []
current_date = last_date

for _ in range(n_forecast):
    if current_date.month == 1:  # Spring -> Summer
        next_month = 7
        next_year = current_date.year
    elif current_date.month == 7:  # Summer -> Fall
        next_month = 10
        next_year = current_date.year
    elif current_date.month == 10:  # Fall -> Next year's Spring
        next_month = 1
        next_year = current_date.year + 1
    current_date = pd.Timestamp(year=next_year, month=next_month, day=1)
    forecast_dates.append(current_date)

forecast_index = pd.DatetimeIndex(forecast_dates)

# Plot future predictions with correct dates
plt.figure(figsize=(12, 6))
plt.plot(df, label="Original Data")
plt.plot(forecast_index, future_predictions, label="Forecast")
plt.title("LSTM Model Forecast")
plt.legend()
plt.show()

# Print forecast with correct dates
forecast_df = pd.DataFrame(future_predictions, index=forecast_index, columns=["Forecast"])
print(forecast_df)

