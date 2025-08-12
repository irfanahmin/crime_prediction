import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import mean_squared_error
import numpy as np

# Pie chart of top categories
def plot_pie_categories(df):
    if 'Category' not in df.columns:
        print("Missing 'Category' column.")
        return
    counts = df['Category'].value_counts()
    if counts.empty:
        print("No category data to plot.")
        return
    plt.figure(figsize=(6,6))
    counts.plot.pie(autopct='%1.0f%%')
    plt.title('Crime Cases by Category')
    plt.ylabel('')
    plt.show()

# Hourly trend for each district
def plot_hourly_trends(df, districts):
    plt.figure(figsize=(10,5))
    # Ensure 'Datetime' parsing and 'Hour'
    if 'Datetime' in df.columns:
        df['Datetime'] = pd.to_datetime(df['Datetime'], errors='coerce')
        df = df.dropna(subset=['Datetime'])
        df['Hour'] = df['Datetime'].dt.hour
    else:
        print("Missing 'Datetime' column.")
        return
    
    for d in districts:
        sub = df[df['PdDistrict'].str.strip().str.upper() == d.strip().upper()]
        print(f"District: {d}, Records: {len(sub)}")
        if sub.empty:
            print(f"No data for district '{d}'.")
        hourly = sub.groupby('Hour').size().reindex(range(24), fill_value=0)
        plt.plot(hourly.index, hourly.values, marker='o', label=d.title())
    
    plt.title('Hourly Trend of Crime')
    plt.xlabel('Hour')
    plt.ylabel('Crime Count')
    plt.legend()
    plt.grid(True)
    plt.show()

# Monthly trend (month 1-12) for each district
def plot_monthly_trends(df, districts):
    plt.figure(figsize=(10,5))
    # Ensure 'Datetime' parsing and 'Month'
    if 'Datetime' in df.columns:
        df['Datetime'] = pd.to_datetime(df['Datetime'], errors='coerce')
        df = df.dropna(subset=['Datetime'])
        df['Month'] = df['Datetime'].dt.month
    else:
        print("Missing 'Datetime' column.")
        return
    
    for d in districts:
        sub = df[df['PdDistrict'].str.strip().str.upper() == d.strip().upper()]
        print(f"District: {d}, Records: {len(sub)}")
        if sub.empty:
            print(f"No data for district '{d}'.")
        monthly = sub.groupby('Month').size().reindex(range(1,13), fill_value=0)
        plt.plot(monthly.index, monthly.values, marker='s', label=d.title())
    
    plt.title('Monthly Trend of Crime')
    plt.xlabel('Month')
    plt.ylabel('Crime Count')
    plt.xticks(range(1,13))
    plt.legend()
    plt.grid(True)
    plt.show()

# Top N locations bar chart
def plot_top_locations(df, n=10):
    if 'Location' not in df.columns:
        print("Missing 'Location' column.")
        return
    top = df['Location'].value_counts().nlargest(n)
    if top.empty:
        print("No location data to plot.")
        return
    plt.figure(figsize=(10,4))
    top.plot.bar()
    plt.title(f'Top {n} Locations vs Crime Count')
    plt.xlabel('Location')
    plt.ylabel('Count')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()

# Simple moving average forecasting and comparison
def plot_forecasting(df):
    if 'Datetime' not in df.columns:
        print("Missing 'Datetime' column for forecasting.")
        return
    df['Datetime'] = pd.to_datetime(df['Datetime'], errors='coerce')
    df = df.dropna(subset=['Datetime'])
    daily = df.resample('D', on='Datetime').size()
    if daily.empty:
        print("No daily data to plot.")
        return
    ma7 = daily.rolling(7).mean()
    plt.figure(figsize=(10,5))
    plt.plot(daily.index, daily.values, label='Actual')
    plt.plot(ma7.index, ma7.values, label='7-day MA')
    plt.title('7-Day Moving Average Forecasting')
    plt.xlabel('Date')
    plt.ylabel('Daily Crime Count')
    plt.legend()
    plt.grid(True)
    plt.show()

# Comparison bar (actual vs MA RMSE)
def plot_comparison(df):
    if 'Datetime' not in df.columns:
        print("Missing 'Datetime' column for forecasting comparison.")
        return
    df['Datetime'] = pd.to_datetime(df['Datetime'], errors='coerce')
    df = df.dropna(subset=['Datetime'])
    daily = df.resample('D', on='Datetime').size()
    ma7 = daily.rolling(7).mean().dropna()
    if daily.empty or ma7.empty:
        print("Insufficient data for comparison.")
        return
    common = daily.loc[ma7.index]
    rmse = np.sqrt(mean_squared_error(common, ma7))
    corr = common.corr(ma7)
    plt.figure(figsize=(5,4))
    plt.bar(['7-day MA'], [rmse], label='RMSE', color='red')
    plt.ylabel('Value')
    plt.title(f'Forecast Comparison\nRMSE: {rmse:.2f}, Corr: {corr:.2f}')
    plt.text(0, rmse, f"{rmse:.1f}", ha='center', va='bottom')
    plt.tight_layout()
    plt.show()
