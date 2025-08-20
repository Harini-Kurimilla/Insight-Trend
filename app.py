import streamlit as st
import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from keras.models import Sequential
from keras.layers import LSTM, Dense
from sklearn.metrics import mean_absolute_error, mean_squared_error
import time
import matplotlib.pyplot as plt

# Function to preprocess the dataset using pandas
def preprocess_data(dataset):
    dataset.fillna(dataset.mean(), inplace=True)
    dataset = dataset.sort_index()
    return dataset

# Function to split the dataset into training and testing sets
def train_test_split(dataset, split_ratio=0.8):
    split_point = int(len(dataset) * split_ratio)
    train_data = dataset.iloc[:split_point]
    test_data = dataset.iloc[split_point:]
    return train_data, test_data

# Fitting ARIMA model and make predictions
def fit_arima_model(train_data, order):
    model = ARIMA(train_data, order=order)
    model_fit = model.fit()
    return model_fit

# Fitting SARIMA model and make predictions
def fit_sarima_model(train_data, order, seasonal_order):
    model = SARIMAX(train_data, order=order, seasonal_order=seasonal_order)
    model_fit = model.fit()
    return model_fit

# Fitting ETS model and make predictions
def fit_ets_model(train_data, seasonal, seasonal_periods):
    model = ETSModel(train_data, error="add", trend="add", seasonal=seasonal, seasonal_periods=seasonal_periods)
    model_fit = model.fit()
    return model_fit

# Fitting LSTM model
def fit_lstm_model(train_data, n_steps):
    X, y = [], []
    for i in range(len(train_data) - n_steps):
        X.append(train_data[i:i + n_steps])
        y.append(train_data[i + n_steps])
    X, y = np.array(X), np.array(y)

    model = Sequential()
    model.add(LSTM(50, activation='relu', input_shape=(n_steps, 1)))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')
    model.fit(X, y, epochs=100, verbose=0)

    return model

# Generating predictions using a model
def generate_predictions(model_fit, test_data, steps):
    predictions = model_fit.forecast(steps=steps)
    return predictions

# Generating LSTM future predictions
def generate_lstm_future_predictions(model, last_window, future_steps):
    future_predictions = []
    for i in range(future_steps):
        prediction = model.predict(last_window.reshape(1, -1, 1))
        future_predictions.append(prediction[0][0])
        last_window = np.append(last_window[1:], prediction[0][0])
    return future_predictions

# Model performance
def evaluate_model(actual, predictions):
    mae = mean_absolute_error(actual, predictions)
    mse = mean_squared_error(actual, predictions)
    rmse = np.sqrt(mse)
    mape = np.mean(np.abs((actual - predictions) / actual)) * 100

    evaluation_metrics = {
        'MAE': mae,
        'MSE': mse,
        'RMSE': rmse,
        'MAPE': mape,
    }
    return evaluation_metrics

# Main function of the dashboard
def main():
    st.set_page_config(
        page_title="InsightTrend",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="auto",
    )

    # Custom CSS style for improved UI
    st.markdown("""
    <style>
    .stApp {
        background-color: #0e1117; 
        color: #ffffff; 
    }
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #4da6ff;
        text-align: center;
        margin-bottom: 1rem;
        text-shadow: 2px 2px 4px #000000;
    }
    .sub-header {
        font-size: 1.5rem;
        font-weight: 500;
        color: #66b3ff;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.2rem;
        font-weight: 600;
        color: #99ccff;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
        border-bottom: 1px solid #4da6ff;
        padding-bottom: 0.5rem;
    }
    .footer {
        padding: 10px;
        color: #b3b3cc;
        text-align: center;
        font-size: 1rem;
        font-style: italic;
        margin-top: 2rem;
        border-top: 1px solid #4da6ff;
        padding-top: 1rem;
    }
    .metric-card {
        background-color: #1a1a2e;
        border-radius: 10px;
        padding: 15px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin-bottom: 15px;
    }
    .model-info {
        background-color: #16213e;
        border-radius: 8px;
        padding: 12px;
        margin-bottom: 10px;
    }
    .highlight {
        color: #ff9900;
        font-weight: bold;
    }
    .success-text {
        color: #00cc66;
        font-weight: bold;
    }
    .info-text {
        color: #4da6ff;
        font-style: italic;
    }
    </style>
    """, unsafe_allow_html=True)

    # Set the title and subheader for web traffic analysis
    st.markdown('<div class="main-header">📈 InsightTrend</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Advanced Time Series Analysis & Forecasting Platform</div>', unsafe_allow_html=True)
    
    with st.sidebar:
        # Add elements to the sidebar
        st.markdown('<div class="section-header">Trend Analysis Models</div>', unsafe_allow_html=True)
        st.write("Our platform includes the following forecasting models:")
        
        with st.expander("ARIMA - Auto Regressive Integrated Moving Average"):
            st.markdown("""
            <div class="model-info">
            - Excellent for short-term forecasting of stationary time series data with clear and consistent patterns.
            - Performs well when there is a strong linear relationship between past and present observations.
            </div>
            """, unsafe_allow_html=True)
            
        with st.expander("SARIMA - Seasonal Auto Regressive Integrated Moving Average"):
            st.markdown("""
            <div class="model-info">
            - Highly effective for forecasting seasonal time series data with recurring patterns and long-term trends.
            - Performs well when there are seasonal effects in the data that need to be captured.
            </div>
            """, unsafe_allow_html=True)
            
        with st.expander("ETS - Errors Trends and Seasonality"):
            st.markdown("""
            <div class="model-info">
            - Ideal for capturing both trend and seasonal components in time series data without requiring differencing.
            - Performs well when dealing with data that exhibits changing error variances over time.
            </div>
            """, unsafe_allow_html=True)
            
        with st.expander("LSTM - Long Short Term Memory"):
            st.markdown("""
            <div class="model-info">
            - Excellent for time series forecasting with long-term dependencies and complex patterns.
            - Performs well when there is a need to capture non-linear relationships in the data and handle long-range dependencies.
            </div>
            """, unsafe_allow_html=True)
        
        if st.button("Developers and Innovators"):
            st.markdown('<div class="section-header">Project Team</div>', unsafe_allow_html=True)
            
            team_info = """
            <div style="text-align: center; margin-bottom: 10px;">
                <div style="font-weight: bold; color: #4da6ff;">B Susheel</div>
                <div><a href="mailto:specialsusheel@gmail.com">Email</a> | <a href="https://www.github.com/specialsusheel/">GitHub</a></div>
            </div>
            <div style="text-align: center; margin-bottom: 10px;">
                <div style="font-weight: bold; color: #4da6ff;">Nitin Sagar B</div>
                <div><a href="mailto:21211a7207@bvrit.ac.in">Email</a> | <a href="https://www.github.com/nitin-sagar-b/">GitHub</a> | <a href="https://www.linkedin.com/in/nitin-sagar-boyeena/">LinkedIn</a></div>
            </div>
            <div style="text-align: center; margin-bottom: 10px;">
                <div style="font-weight: bold; color: #4da6ff;">Md Reshma</div>
                <div><a href="mailto:21211a7243@bvrit.ac.in">Email</a></div>
            </div>
            """
            st.markdown(team_info, unsafe_allow_html=True)

    # Upload the dataset for time series analysis
    st.markdown('<div class="section-header">Upload your Time Series Dataset</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file is not None:
        # Preprocess the dataset
        dataset = pd.read_csv(uploaded_file)

        # Raw data display
        st.markdown('<div class="section-header">Raw Data</div>', unsafe_allow_html=True)
        st.dataframe(dataset, height=300)

        # Getting user input for datetime column and target column
        col1, col2 = st.columns(2)
        with col1:
            datetime_column = st.text_input("Enter the column name for the datetime (timestamp) data:")
        with col2:
            target_column_name = st.text_input("Enter the column name for the target data to analyze:")

        # Check if the user has entered valid column names
        if datetime_column == "" or target_column_name == "":
            st.info("Please enter the above column names to proceed further.")
            return

        # Check if the entered columns exist in the dataset
        if datetime_column not in dataset.columns or target_column_name not in dataset.columns:
            st.error("One or both of the entered column names do not exist in the dataset.")
            return

        # Convert the datetime column to datetime type and set it as the index
        dataset[datetime_column] = pd.to_datetime(dataset[datetime_column])
        dataset.set_index(datetime_column, inplace=True)

        # Use the user-provided target column
        target_column = target_column_name

        # Split the dataset into training and testing sets
        train_data, test_data = train_test_split(dataset)
        
        # Model configuration section
        st.markdown('<div class="section-header">Model Configuration</div>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        with col1:
            # ARIMA and SARIMA configuration
            st.markdown('<div class="model-info">ARIMA & SARIMA Configuration</div>', unsafe_allow_html=True)
            arima_p = st.slider("ARIMA p (AR order)", 0, 5, 1)
            arima_d = st.slider("ARIMA d (Differencing)", 0, 2, 1)
            arima_q = st.slider("ARIMA q (MA order)", 0, 5, 1)
            
            sarima_P = st.slider("SARIMA P (Seasonal AR order)", 0, 2, 1)
            sarima_D = st.slider("SARIMA D (Seasonal Differencing)", 0, 1, 1)
            sarima_Q = st.slider("SARIMA Q (Seasonal MA order)", 0, 2, 1)
            seasonal_period = st.slider("Seasonal Period", 4, 24, 12)
            
        with col2:
            # ETS and LSTM configuration
            st.markdown('<div class="model-info">ETS & LSTM Configuration</div>', unsafe_allow_html=True)
            ets_seasonal = st.selectbox("ETS Seasonal Type", ["add", "mul", "none"], 0)
            ets_seasonal_periods = st.slider("ETS Seasonal Periods", 4, 24, 12)
            
            lstm_n_steps = st.slider("LSTM Time Steps", 5, 20, 10)
            lstm_epochs = st.slider("LSTM Training Epochs", 50, 200, 100)

        # Model Order Selection
        arima_order = (arima_p, arima_d, arima_q)
        sarima_order = (arima_p, arima_d, arima_q)
        sarima_seasonal_order = (sarima_P, sarima_D, sarima_Q, seasonal_period)

        # Start model training
        if st.button("Train Models"):
            progress_bar = st.progress(0)
            progress_message = st.empty()

            # Fit ARIMA model
            with st.spinner("Training ARIMA model..."):
                arima_model_fit = fit_arima_model(train_data[target_column], arima_order)
                progress_bar.progress(25)
                progress_message.success("ARIMA model trained successfully!")

            # Fit SARIMA model
            with st.spinner("Training SARIMA model..."):
                sarima_model_fit = fit_sarima_model(train_data[target_column], sarima_order, sarima_seasonal_order)
                progress_bar.progress(50)
                progress_message.success("SARIMA model trained successfully!")

            # Fit ETS model
            with st.spinner("Training ETS model..."):
                ets_model_fit = fit_ets_model(train_data[target_column], ets_seasonal, ets_seasonal_periods)
                progress_bar.progress(75)
                progress_message.success("ETS model trained successfully!")

            # Fit LSTM model
            with st.spinner("Training LSTM model..."):
                lstm_model = fit_lstm_model(train_data[target_column].values.reshape(-1, 1), lstm_n_steps)
                progress_bar.progress(100)
                progress_message.success("All models trained successfully!")

            # Generate predictions for each model
            with st.spinner("Generating predictions..."):
                arima_predictions = generate_predictions(arima_model_fit, test_data[target_column], len(test_data))
                sarima_predictions = generate_predictions(sarima_model_fit, test_data[target_column], len(test_data))
                ets_predictions = generate_predictions(ets_model_fit, test_data[target_column], len(test_data))

                lstm_predictions = []
                for i in range(len(test_data) - lstm_n_steps + 1):
                    lstm_input = test_data[target_column].values[i:i + lstm_n_steps].reshape(1, -1, 1)
                    lstm_prediction = lstm_model.predict(lstm_input)
                    lstm_predictions.append(lstm_prediction[0][0])

                lstm_predictions = np.array(lstm_predictions)
            
            # Evaluate model performance for testing data
            arima_evaluation = evaluate_model(test_data[target_column], arima_predictions)
            sarima_evaluation = evaluate_model(test_data[target_column], sarima_predictions)
            ets_evaluation = evaluate_model(test_data[target_column], ets_predictions)
            lstm_evaluation = evaluate_model(test_data[target_column][lstm_n_steps - 1:], lstm_predictions)

            # Display the testing dataset and predictions for all models
            st.markdown('<div class="section-header">Testing Data vs. Model Predictions</div>', unsafe_allow_html=True)

            # Combine the actual and predicted values into a single DataFrame
            combined_df = pd.DataFrame({
                'Actual': test_data[target_column],
                'ARIMA Predicted': arima_predictions,
                'SARIMA Predicted': sarima_predictions,
                'ETS Predicted': ets_predictions,
                'LSTM Predicted': np.concatenate((np.full(lstm_n_steps - 1, np.nan), lstm_predictions)),
            })

            # Visualization section
            st.line_chart(combined_df)
            
            # Display evaluation metrics for all models
            st.markdown('<div class="section-header">Model Evaluation Metrics for Testing Data</div>', unsafe_allow_html=True)

            col1, col2 = st.columns(2)  # Split the screen into two columns

            # ARIMA Evaluation Metrics
            with col1:
                st.markdown('<div class="metric-card">ARIMA Evaluation Metrics:</div>', unsafe_allow_html=True)
                st.write(arima_evaluation)

            # LSTM Evaluation Metrics
            with col2:
                st.markdown('<div class="metric-card">LSTM Evaluation Metrics:</div>', unsafe_allow_html=True)
                st.write(lstm_evaluation)

            # SARIMA Evaluation Metrics
            with col1:
                st.markdown('<div class="metric-card">SARIMA Evaluation Metrics:</div>', unsafe_allow_html=True)
                st.write(sarima_evaluation)

            # ETS Evaluation Metrics
            with col2:
                st.markdown('<div class="metric-card">ETS Evaluation Metrics:</div>', unsafe_allow_html=True)
                st.write(ets_evaluation)
            
            testing_models = {
                'ARIMA': arima_evaluation['RMSE'],
                'SARIMA': sarima_evaluation['RMSE'],
                'ETS': ets_evaluation['RMSE'],
                'LSTM': lstm_evaluation['RMSE'],
            }
            best_testing_model = min(testing_models, key=testing_models.get)
            st.markdown(f'<div class="success-text">The best model for testing data is: {best_testing_model}</div>', unsafe_allow_html=True)

            # Make predictions for time steps beyond the last time step of the testing dataset
            st.markdown('<div class="section-header">Future Predictions</div>', unsafe_allow_html=True)

            future_time_steps = st.number_input("Enter the number of future time steps to predict:", value=30, min_value=1, max_value=300)

            # Generate future predictions for each model
            future_arima_predictions = generate_predictions(arima_model_fit, dataset[target_column], future_time_steps)
            future_sarima_predictions = generate_predictions(sarima_model_fit, dataset[target_column], future_time_steps)
            future_ets_predictions = generate_predictions(ets_model_fit, dataset[target_column], future_time_steps)

            # Generate future predictions for LSTM
            last_window = dataset[target_column].values[-lstm_n_steps:]
            future_lstm_predictions = generate_lstm_future_predictions(lstm_model, last_window, future_time_steps)

            # Combine future predictions into a single DataFrame
            future_df = pd.DataFrame({
                'ARIMA Predicted': future_arima_predictions,
                'SARIMA Predicted': future_sarima_predictions,
                'ETS Predicted': future_ets_predictions,
                'LSTM Predicted': future_lstm_predictions,
            })

            # Visualization of future predictions
            st.line_chart(future_df)
            st.dataframe(future_df)

            # Evaluate model performance for future predictions
            future_arima_evaluation = evaluate_model(dataset[target_column][-future_time_steps:], future_arima_predictions)
            future_sarima_evaluation = evaluate_model(dataset[target_column][-future_time_steps:], future_sarima_predictions)
            future_ets_evaluation = evaluate_model(dataset[target_column][-future_time_steps:], future_ets_predictions)
            future_lstm_evaluation = evaluate_model(dataset[target_column][-future_time_steps:], future_lstm_predictions)

            # Display evaluation metrics for future predictions
            st.markdown('<div class="section-header">Model Evaluation Metrics for Future Predictions</div>', unsafe_allow_html=True)

            col1, col2 = st.columns(2)  # Split the screen into two columns

            # ARIMA Evaluation Metrics for Future Predictions
            with col1:
                st.markdown('<div class="metric-card">ARIMA Evaluation Metrics for Future Predictions:</div>', unsafe_allow_html=True)
                st.write(future_arima_evaluation)

            # SARIMA Evaluation Metrics for Future Predictions
            with col1:
                st.markdown('<div class="metric-card">SARIMA Evaluation Metrics for Future Predictions:</div>', unsafe_allow_html=True)
                st.write(future_sarima_evaluation)

            # LSTM Evaluation Metrics for Future Predictions
            with col2:
                st.markdown('<div class="metric-card">LSTM Evaluation Metrics for Future Predictions:</div>', unsafe_allow_html=True)
                st.write(future_lstm_evaluation)

            # ETS Evaluation Metrics for Future Predictions
            with col2:
                st.markdown('<div class="metric-card">ETS Evaluation Metrics for Future Predictions:</div>', unsafe_allow_html=True)
                st.write(future_ets_evaluation)

            future_models = {
                'ARIMA': future_arima_evaluation['RMSE'],
                'SARIMA': future_sarima_evaluation['RMSE'],
                'ETS': future_ets_evaluation['RMSE'],
                'LSTM': future_lstm_evaluation['RMSE'],
            }
            best_future_model = min(future_models, key=future_models.get)
            st.markdown(f'<div class="success-text">The best model for future predictions is: {best_future_model}</div>', unsafe_allow_html=True)

            # Exporting predictions to CSV
            if st.button("Export Predictions to CSV"):
                with st.spinner("Exporting predictions to CSV..."):
                    combined_df.to_csv("predictions.csv", index=True)
                    future_df.to_csv("future_predictions.csv", index=True)
                    time.sleep(1)
                st.success("Predictions exported to predictions.csv and future_predictions.csv!")

    # Footer
    st.markdown('<div class="footer">InsightTrend - Revealing Patterns, Predicting Futures</div>', unsafe_allow_html=True)

if __name__ == "__main__":
    main()