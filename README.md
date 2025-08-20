# 📈 InsightTrend

## Advanced Time Series Analysis & Forecasting Platform

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://insighttrend.streamlit.app/)

## 📖 Overview

InsightTrend is a powerful web application designed to enhance decision-making through advanced time series forecasting. The platform combines multiple state-of-the-art forecasting techniques (ARIMA, SARIMA, ETS, and LSTM) to deliver highly accurate predictions for time series data analysis, trend forecasting, and pattern recognition.

## ✨ Key Features

- **🔄 Multi-Model Forecasting**: Integrates multiple forecasting algorithms to provide robust predictions
- **📊 Interactive Visualizations**: Dynamic charts for comparing model performance and predictions
- **🎛️ Customizable Parameters**: Fine-tune model parameters to optimize forecasting accuracy
- **📈 Comprehensive Metrics**: Evaluate models using MAE, MSE, RMSE, and MAPE
- **🔮 Future Predictions**: Generate and visualize forecasts for future time periods
- **📤 Export Functionality**: Save prediction results to CSV for further analysis

## 🛠️ Installation

### Prerequisites
- Python 3.8+
- pip package manager

### Setup Instructions

1. Clone the repository:
   ```bash
   git clone https://github.com/Harini-Kurimilla/InsightTrend.git
   ```
2. Navigate to the project directory:
   ```bash
   cd flowscope
   ```
3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## 🚀 Usage

1. Run the Streamlit application:
   ```bash
   streamlit run app.py
   ```
2. Open the application in your web browser (usually http://localhost:8501).

## 🗂️ Application Flow

### Preprocessing Data

- **📥 Data Upload**: Users upload their time-stamped dataset in CSV format.
- **🧹 Data Cleaning**: Missing values are filled with the mean of the column, and the data is sorted by the timestamp.

### Model Training and Predictions

1. **🔢 ARIMA**: Suitable for short-term forecasting of stationary data.
2. **📅 SARIMA**: Ideal for capturing seasonal patterns and long-term trends.
3. **🔄 ETS**: Models error, trend, and seasonality without requiring differencing.
4. **🧠 LSTM**: Captures long-term dependencies and non-linear relationships in the data.

### Evaluation and Visualization

- **📊 Model Evaluation**: Calculates MAE, MSE, RMSE, and MAPE for each model on the testing data.
- **🔮 Future Predictions**: Generates predictions for future time steps and evaluates model performance.
- **📉 Visualizations**: Displays actual vs. predicted values and future predictions using interactive charts.

