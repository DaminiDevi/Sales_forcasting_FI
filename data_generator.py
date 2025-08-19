"""
Data Generator for AI-Powered Sales Forecasting Dashboard
Creates realistic retail sales data with seasonality, trends, and noise
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

def generate_sales_data(start_date='2020-01-01', periods=1095, seed=42):
    """
    Generate realistic retail sales data with:
    - Daily seasonality (weekend effects)
    - Weekly seasonality (day of week patterns)
    - Monthly seasonality (holiday effects)
    - Yearly trends
    - Random noise
    """
    np.random.seed(seed)
    random.seed(seed)
    
    # Create date range
    dates = pd.date_range(start=start_date, periods=periods, freq='D')
    
    # Base trend (gradual increase over time)
    base_trend = np.linspace(1000, 1500, periods)
    
    # Yearly seasonality (holiday effects)
    yearly_seasonality = 200 * np.sin(2 * np.pi * np.arange(periods) / 365.25)
    
    # Monthly seasonality (business cycles)
    monthly_seasonality = 100 * np.sin(2 * np.pi * np.arange(periods) / 30.44)
    
    # Weekly seasonality (weekend vs weekday)
    weekly_pattern = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.3, 1.5] * (periods // 7 + 1))[:periods]
    
    # Daily seasonality (business hours)
    daily_pattern = np.ones(periods)
    for i, date in enumerate(dates):
        if date.weekday() < 5:  # Weekday
            daily_pattern[i] = 1.2
        else:  # Weekend
            daily_pattern[i] = 0.8
    
    # Holiday effects
    holiday_boost = np.zeros(periods)
    for i, date in enumerate(dates):
        # Christmas season (Dec 15-25)
        if date.month == 12 and 15 <= date.day <= 25:
            holiday_boost[i] = 300
        # Black Friday (last Friday of November)
        elif date.month == 11 and date.weekday() == 4:
            if date.day >= 22:  # Last week of November
                holiday_boost[i] = 400
        # Summer sales (July)
        elif date.month == 7:
            holiday_boost[i] = 150
    
    # Random noise
    noise = np.random.normal(0, 50, periods)
    
    # Combine all components
    sales = (base_trend + yearly_seasonality + monthly_seasonality + 
             holiday_boost + noise) * weekly_pattern * daily_pattern
    
    # Ensure sales are positive
    sales = np.maximum(sales, 100)
    
    # Create DataFrame
    df = pd.DataFrame({
        'date': dates,
        'sales': sales.round(2),
        'day_of_week': dates.day_name(),
        'month': dates.month_name(),
        'quarter': dates.quarter,
        'year': dates.year,
        'is_weekend': dates.weekday >= 5
    })
    
    return df

def generate_product_data(sales_df, num_products=5):
    """Generate product-level sales breakdown"""
    products = ['Electronics', 'Clothing', 'Home & Garden', 'Books', 'Sports']
    
    product_data = []
    for _, row in sales_df.iterrows():
        total_sales = row['sales']
        
        # Generate product mix with some correlation to total sales
        base_mix = [0.3, 0.25, 0.2, 0.15, 0.1]  # Base percentages
        
        # Add some variation based on total sales
        variation = (total_sales - 1000) / 1000 * 0.1
        
        for i, product in enumerate(products):
            product_sales = total_sales * (base_mix[i] + variation + np.random.normal(0, 0.02))
            product_data.append({
                'date': row['date'],
                'product': product,
                'sales': max(0, product_sales),
                'total_daily_sales': total_sales
            })
    
    return pd.DataFrame(product_data)

def generate_customer_data(sales_df, num_customers=1000):
    """Generate customer-level data for segmentation analysis"""
    np.random.seed(42)
    
    customers = []
    for i in range(num_customers):
        # Customer characteristics
        age = np.random.normal(35, 12)
        age = max(18, min(80, age))
        
        income_level = np.random.choice(['Low', 'Medium', 'High'], p=[0.3, 0.5, 0.2])
        
        # Customer segment based on age and income
        if age < 30 and income_level == 'High':
            segment = 'Young Professional'
        elif age > 50 and income_level == 'High':
            segment = 'Established Professional'
        elif age < 35:
            segment = 'Young Adult'
        else:
            segment = 'Family'
        
        # Generate purchase history
        num_purchases = np.random.poisson(5)  # Average 5 purchases
        avg_purchase = np.random.normal(150, 50)
        
        customers.append({
            'customer_id': f'CUST_{i:04d}',
            'age': int(age),
            'income_level': income_level,
            'segment': segment,
            'num_purchases': num_purchases,
            'avg_purchase': max(10, avg_purchase),
            'total_spent': num_purchases * avg_purchase
        })
    
    return pd.DataFrame(customers)

def save_sample_data():
    """Generate and save sample data files"""
    print("Generating sample sales data...")
    
    # Generate main sales data
    sales_df = generate_sales_data()
    sales_df.to_csv('data/daily_sales.csv', index=False)
    
    # Generate product breakdown
    product_df = generate_product_data(sales_df)
    product_df.to_csv('data/product_sales.csv', index=False)
    
    # Generate customer data
    customer_df = generate_customer_data(sales_df)
    customer_df.to_csv('data/customer_data.csv', index=False)
    
    # Create aggregated weekly and monthly data
    weekly_sales = sales_df.set_index('date').resample('W')['sales'].sum().reset_index()
    weekly_sales.to_csv('data/weekly_sales.csv', index=False)
    
    monthly_sales = sales_df.set_index('date').resample('M')['sales'].sum().reset_index()
    monthly_sales.to_csv('data/monthly_sales.csv', index=False)
    
    print("Sample data generated successfully!")
    print(f"Daily sales: {len(sales_df)} records")
    print(f"Product sales: {len(product_df)} records")
    print(f"Customer data: {len(customer_df)} records")
    
    return sales_df, product_df, customer_df

if __name__ == "__main__":
    # Create data directory if it doesn't exist
    import os
    os.makedirs('data', exist_ok=True)
    
    # Generate and save sample data
    sales_df, product_df, customer_df = save_sample_data()
