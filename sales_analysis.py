"""
Sales Analysis and Forecasting Script
Generates insights and forecasts for sales data
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Import our custom modules
from data_generator import generate_sales_data, generate_product_data, generate_customer_data
from forecasting_models import SalesForecaster

def run_analysis():
    """Run complete sales analysis"""
    print("🚀 Starting Sales Analysis...")
    
    # Load or generate data
    try:
        daily_sales = pd.read_csv('data/daily_sales.csv')
        product_sales = pd.read_csv('data/product_sales.csv')
        customer_data = pd.read_csv('data/customer_data.csv')
        
        daily_sales['date'] = pd.to_datetime(daily_sales['date'])
        product_sales['date'] = pd.to_datetime(product_sales['date'])
        print("✅ Data loaded successfully!")
        
    except FileNotFoundError:
        print("📊 Generating sample data...")
        daily_sales = generate_sales_data()
        product_sales = generate_product_data(daily_sales)
        customer_data = generate_customer_data(daily_sales)
        print("✅ Sample data generated!")
    
    # Basic analysis
    print(f"\n📈 Sales Overview:")
    print(f"   Total Sales: ${daily_sales['sales'].sum():,.0f}")
    print(f"   Average Daily: ${daily_sales['sales'].mean():,.0f}")
    print(f"   Best Day: ${daily_sales['sales'].max():,.0f}")
    print(f"   Period: {len(daily_sales)} days")
    
    # Product analysis
    print(f"\n🛍️ Product Performance:")
    product_summary = product_sales.groupby('product')['sales'].sum().sort_values(ascending=False)
    for product, sales in product_summary.items():
        print(f"   {product}: ${sales:,.0f}")
    
    # Customer analysis
    print(f"\n👥 Customer Segments:")
    segment_counts = customer_data['segment'].value_counts()
    for segment, count in segment_counts.items():
        print(f"   {segment}: {count} customers")
    
    # Forecasting
    print(f"\n🔮 Generating forecasts...")
    forecaster = SalesForecaster(daily_sales)
    
    # Prophet forecast
    prophet_forecast = forecaster.prophet_forecast(90)
    if prophet_forecast is not None:
        print("   ✅ Prophet forecast generated")
    
    # ML forecast
    ml_forecast = forecaster.ml_forecast(90, 'random_forest')
    if ml_forecast is not None:
        print("   ✅ ML forecast generated")
    
    print("\n🎯 Analysis complete! Run 'streamlit run sales_dashboard.py' for interactive dashboard")

if __name__ == "__main__":
    run_analysis()
