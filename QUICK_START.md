# 🚀 Quick Start Guide

## ⚡ Get Started in 3 Steps

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

**Note**: If you encounter issues with Prophet, try:
```bash
conda install -c conda-forge prophet
# or
pip install prophet==1.1.4
```

### 2. Generate Sample Data
```bash
python data_generator.py
```

### 3. Launch Dashboard
```bash
python run_dashboard.py
# or
streamlit run sales_dashboard.py
```

## 🎯 What You'll Get

✅ **Interactive Dashboard** with real-time visualizations  
✅ **Multiple Forecasting Models** (Prophet, SARIMA, ML)  
✅ **Sales Trend Analysis** with seasonality detection  
✅ **Product Performance** breakdown by category  
✅ **Customer Segmentation** analysis  
✅ **Export Capabilities** for further analysis  

## 📊 Dashboard Features

- **Overview Metrics**: Total sales, growth rates, best/worst days
- **Trend Analysis**: Daily, weekly, and monthly patterns
- **Forecasting**: Choose from 4 different forecasting methods
- **Product Analysis**: Category performance over time
- **Customer Insights**: Demographic and behavioral analysis

## 🔧 Troubleshooting

**Dashboard won't start?**
- Check if Streamlit is installed: `pip install streamlit`
- Verify Python version: 3.8+ required

**Forecasting errors?**
- Install Prophet: `pip install prophet`
- Install statsmodels: `pip install statsmodels`

**Data issues?**
- Regenerate data: `python data_generator.py`
- Check data folder exists

## 📱 Access Dashboard

Once launched, open your browser to:
```
http://localhost:8501
```

## 🎉 You're Ready!

Explore the dashboard, try different forecasting models, and analyze your sales data!
