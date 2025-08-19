#!/usr/bin/env python3
"""
Simple Dashboard Launcher
Starts the Sales Forecasting Dashboard
"""

import subprocess
import sys
import time
import webbrowser
from pathlib import Path

def main():
    """Launch the dashboard"""
    print("🚀 Starting Sales Forecasting Dashboard...")
    print("📊 Dashboard will open in your browser")
    print("🔄 Press Ctrl+C to stop the dashboard")
    print("-" * 50)
    
    # Check if data exists
    data_dir = Path("data")
    if not data_dir.exists() or not list(data_dir.glob("*.csv")):
        print("📊 Generating sample data...")
        try:
            from data_generator import save_sample_data
            save_sample_data()
            print("✅ Sample data generated!")
        except Exception as e:
            print(f"⚠️  Warning: Could not generate data: {e}")
    
    try:
        # Launch Streamlit
        print("🌐 Starting Streamlit server...")
        process = subprocess.Popen([
            sys.executable, "-m", "streamlit", "run", "sales_dashboard.py",
            "--server.port", "8501",
            "--server.headless", "false"
        ])
        
        # Wait a moment for server to start
        time.sleep(3)
        
        # Open browser
        print("🌐 Opening dashboard in browser...")
        webbrowser.open("http://localhost:8501")
        
        print("✅ Dashboard is running at: http://localhost:8501")
        print("🔄 Press Ctrl+C to stop")
        
        # Wait for user to stop
        process.wait()
        
    except KeyboardInterrupt:
        print("\n🛑 Stopping dashboard...")
        if 'process' in locals():
            process.terminate()
        print("✅ Dashboard stopped")
    except Exception as e:
        print(f"❌ Error: {e}")
        print("💡 Try running: streamlit run sales_dashboard.py")

if __name__ == "__main__":
    main()
