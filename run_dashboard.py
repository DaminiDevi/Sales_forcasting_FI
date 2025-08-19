#!/usr/bin/env python3
"""
Dashboard Launcher Script
Quick start for the Sales Forecasting Dashboard
"""

import subprocess
import sys
import os
from pathlib import Path

def check_dependencies():
    """Check if required packages are installed"""
    required_packages = [
        'streamlit', 'pandas', 'numpy', 'plotly', 
        'prophet', 'scikit-learn', 'statsmodels'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print("❌ Missing required packages:")
        for package in missing_packages:
            print(f"   - {package}")
        print("\n💡 Install with: pip install -r requirements.txt")
        return False
    
    print("✅ All required packages are installed!")
    return True

def check_data():
    """Check if sample data exists"""
    data_dir = Path("data")
    required_files = ["daily_sales.csv", "product_sales.csv", "customer_data.csv"]
    
    if not data_dir.exists():
        print("📊 Sample data not found. Generating...")
        try:
            from data_generator import save_sample_data
            save_sample_data()
            print("✅ Sample data generated successfully!")
            return True
        except Exception as e:
            print(f"❌ Error generating data: {e}")
            return False
    
    missing_files = []
    for file in required_files:
        if not (data_dir / file).exists():
            missing_files.append(file)
    
    if missing_files:
        print(f"📊 Missing data files: {', '.join(missing_files)}")
        print("💡 Regenerating sample data...")
        try:
            from data_generator import save_sample_data
            save_sample_data()
            print("✅ Sample data regenerated successfully!")
        except Exception as e:
            print(f"❌ Error regenerating data: {e}")
            return False
    
    print("✅ Sample data is ready!")
    return True

def launch_dashboard():
    """Launch the Streamlit dashboard"""
    print("\n🚀 Launching Sales Forecasting Dashboard...")
    print("📊 Dashboard will open in your browser")
    print("🔄 Press Ctrl+C to stop the dashboard")
    print("-" * 50)
    
    try:
        # Launch Streamlit
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", "sales_dashboard.py",
            "--server.port", "8501",
            "--server.headless", "false"
        ])
    except KeyboardInterrupt:
        print("\n🛑 Dashboard stopped by user")
    except Exception as e:
        print(f"❌ Error launching dashboard: {e}")

def main():
    """Main launcher function"""
    print("=" * 60)
    print("📊 AI-Powered Sales Forecasting Dashboard")
    print("=" * 60)
    
    # Check dependencies
    if not check_dependencies():
        sys.exit(1)
    
    # Check data
    if not check_data():
        sys.exit(1)
    
    # Launch dashboard
    launch_dashboard()

if __name__ == "__main__":
    main()
