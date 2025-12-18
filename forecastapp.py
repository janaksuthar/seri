import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import pickle
from statsmodels.tsa.statespace.sarimax import SARIMAX

# --- Load Model and Data ---
# In a real Streamlit app, these files would be deployed alongside the app.
try:
    with open('sarimax_model.pkl', 'rb') as pkl_file:
        sarimax_model_fit = pickle.load(pkl_file)
    st.success('SARIMAX model loaded successfully!')
except FileNotFoundError:
    st.error('Error: sarimax_model.pkl not found. Please ensure the model file is in the same directory as the app.')
    st.stop() # Stop the app if model is not found

try:
    with open('df1_data.pkl', 'rb') as pkl_file:
        df1 = pickle.load(pkl_file)
    st.success('Historical data (df1) loaded successfully!')
except FileNotFoundError:
    st.error('Error: df1_data.pkl not found. Please ensure the data file is in the same directory as the app.')
    st.stop() # Stop the app if data is not found

# --- Streamlit UI ---
st.title('Tractor Sales Forecast with SARIMAX')

st.sidebar.header('Forecast Settings')
forecast_months = st.sidebar.slider('Number of months to forecast', min_value=1, max_value=36, value=12)

if st.sidebar.button('Generate Forecast'):
    if 'sarimax_model_fit' in locals() and 'df1' in locals():
        # Generate future predictions using the trained SARIMAX model
        start_idx = len(df1)
        end_idx = len(df1) + forecast_months - 1

        future_forecast = sarimax_model_fit.predict(start=start_idx, end=end_idx)

        # Create future dates for the forecast for visualization
        last_date = df1.index[-1]
        future_dates = pd.date_range(start=last_date, periods=forecast_months + 1, freq='MS')[1:]
        future_forecast.index = future_dates

        st.subheader(f'SARIMAX Forecast for the next {forecast_months} months')

        fig, ax = plt.subplots(figsize=(15, 7))

        # Plot historical data
        ax.plot(df1, label='Historical Data', color='blue')
        # Plot the forecasted values
        ax.plot(future_forecast, label='SARIMAX Forecast', color='green', linestyle='--')

        ax.set_title('Tractor Sales: Historical Data and SARIMAX Forecast')
        ax.set_xlabel('Date')
        ax.set_ylabel('Number of Tractor Sold')
        ax.legend()
        ax.grid(True)
        st.pyplot(fig)

        st.subheader('Forecasted Values')
        st.write(future_forecast)
    else:
        st.warning('Model or data not loaded. Please check the file paths.')

else:
    st.info('Adjust the number of months to forecast and click "Generate Forecast" to see predictions.')
