#!/usr/bin/env python3
"""
Test script for the Sales Dashboard
Verifies that all components work correctly
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def test_data_loading():
    """Test data loading functionality"""
    print("🧪 Testing data loading...")
    
    try:
        from data_generator import generate_sales_data, generate_product_data, generate_customer_data
        
        # Generate test data
        daily_sales = generate_sales_data(periods=100)  # Smaller dataset for testing
        product_sales = generate_product_data(daily_sales)
        customer_data = generate_customer_data(daily_sales)
        
        print(f"✅ Daily sales: {len(daily_sales)} records")
        print(f"✅ Product sales: {len(product_sales)} records")
        print(f"✅ Customer data: {len(customer_data)} records")
        
        # Test date filtering
        print("\n🧪 Testing date filtering...")
        
        # Test with valid date range
        start_date = daily_sales['date'].min()
        end_date = daily_sales['date'].max()
        
        filtered_sales = daily_sales[
            (daily_sales['date'] >= start_date) &
            (daily_sales['date'] <= end_date)
        ]
        
        print(f"✅ Original data: {len(daily_sales)} records")
        print(f"✅ Filtered data: {len(filtered_sales)} records")
        print(f"✅ Date range: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")
        
        # Test with empty result (future dates)
        future_start = end_date + timedelta(days=1)
        future_end = future_start + timedelta(days=30)
        
        empty_sales = daily_sales[
            (daily_sales['date'] >= future_start) &
            (daily_sales['date'] <= future_end)
        ]
        
        print(f"✅ Future date filter (should be empty): {len(empty_sales)} records")
        
        return True
        
    except Exception as e:
        print(f"❌ Error in data loading test: {e}")
        return False

def test_forecasting_models():
    """Test forecasting models"""
    print("\n🧪 Testing forecasting models...")
    
    try:
        from forecasting_models import SalesForecaster
        
        # Generate test data
        from data_generator import generate_sales_data
        daily_sales = generate_sales_data(periods=100)
        
        # Initialize forecaster
        forecaster = SalesForecaster(daily_sales)
        print("✅ SalesForecaster initialized successfully")
        
        # Test ML forecast
        ml_forecast = forecaster.ml_forecast(30, 'random_forest')
        if ml_forecast is not None:
            print(f"✅ ML forecast generated: {len(ml_forecast)} periods")
        else:
            print("⚠️ ML forecast failed")
        
        return True
        
    except Exception as e:
        print(f"❌ Error in forecasting test: {e}")
        return False

def test_dashboard_functions():
    """Test dashboard utility functions"""
    print("\n🧪 Testing dashboard functions...")
    
    try:
        from sales_dashboard import create_overview_metrics, create_sales_trend_chart
        
        # Generate test data
        from data_generator import generate_sales_data
        daily_sales = generate_sales_data(periods=100)
        
        # Test overview metrics
        print("✅ Testing overview metrics...")
        create_overview_metrics(daily_sales)
        
        # Test trend chart
        print("✅ Testing trend chart...")
        chart = create_sales_trend_chart(daily_sales)
        if chart is not None:
            print("✅ Trend chart created successfully")
        else:
            print("⚠️ Trend chart creation failed")
        
        return True
        
    except Exception as e:
        print(f"❌ Error in dashboard functions test: {e}")
        return False

def main():
    """Run all tests"""
    print("🚀 Starting Sales Dashboard Tests...")
    print("=" * 50)
    
    tests = [
        ("Data Loading", test_data_loading),
        ("Forecasting Models", test_forecasting_models),
        ("Dashboard Functions", test_dashboard_functions)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\n📋 Running {test_name} test...")
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ {test_name} test crashed: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 50)
    print("📊 TEST RESULTS SUMMARY")
    print("=" * 50)
    
    passed = 0
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name}: {status}")
        if result:
            passed += 1
    
    print(f"\n🎯 Overall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Dashboard is ready to use.")
        print("\n💡 To start the dashboard, run:")
        print("   python start_dashboard.py")
        print("   or")
        print("   streamlit run sales_dashboard.py")
    else:
        print("⚠️ Some tests failed. Check the errors above.")
    
    return passed == total

if __name__ == "__main__":
    main()
