"""
AI-Powered Sales Forecasting Dashboard
Interactive dashboard for sales trend analysis and forecasting
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Import our custom modules
from data_generator import generate_sales_data, generate_product_data, generate_customer_data
from forecasting_models import SalesForecaster

# Page configuration
st.set_page_config(
    page_title="Sales Forecasting Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: bold;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .forecast-card {
        background-color: #ffffff;
        padding: 1.5rem;
        border-radius: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

def load_data():
    """Load or generate sample data"""
    try:
        # Try to load existing data
        daily_sales = pd.read_csv('data/daily_sales.csv')
        product_sales = pd.read_csv('data/product_sales.csv')
        customer_data = pd.read_csv('data/customer_data.csv')
        
        # Convert date columns
        daily_sales['date'] = pd.to_datetime(daily_sales['date'])
        product_sales['date'] = pd.to_datetime(product_sales['date'])
        
        return daily_sales, product_sales, customer_data
        
    except FileNotFoundError:
        # Generate sample data if files don't exist
        st.info("Sample data not found. Generating new sample data...")
        
        # Create data directory
        import os
        os.makedirs('data', exist_ok=True)
        
        # Generate data
        daily_sales = generate_sales_data()
        product_sales = generate_product_data(daily_sales)
        customer_data = generate_customer_data(daily_sales)
        
        # Save data
        daily_sales.to_csv('data/daily_sales.csv', index=False)
        product_sales.to_csv('data/product_sales.csv', index=False)
        customer_data.to_csv('data/customer_data.csv', index=False)
        
        return daily_sales, product_sales, customer_data

def create_overview_metrics(daily_sales):
    """Create overview metrics cards"""
    # Check if data is empty
    if daily_sales.empty:
        st.warning("⚠️ No data available for the selected date range. Please adjust your date selection.")
        return
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_sales = daily_sales['sales'].sum()
        # Calculate delta safely
        if len(daily_sales) >= 60:
            recent_30 = daily_sales['sales'].iloc[-30:].sum()
            previous_30 = daily_sales['sales'].iloc[-60:-30].sum()
            delta = recent_30 - previous_30
        else:
            delta = 0
        st.metric(
            label="Total Sales",
            value=f"${total_sales:,.0f}",
            delta=f"${delta:,.0f}"
        )
    
    with col2:
        avg_daily_sales = daily_sales['sales'].mean()
        # Calculate growth rate safely
        if len(daily_sales) >= 30 and avg_daily_sales > 0:
            recent_30_avg = daily_sales['sales'].iloc[-30:].mean()
            growth_rate = ((recent_30_avg / avg_daily_sales - 1) * 100) if avg_daily_sales > 0 else 0
        else:
            growth_rate = 0
        st.metric(
            label="Avg Daily Sales",
            value=f"${avg_daily_sales:,.0f}",
            delta=f"{growth_rate:+.1f}%"
        )
    
    with col3:
        # Safely find best day
        if not daily_sales['sales'].empty and daily_sales['sales'].notna().any():
            best_day_idx = daily_sales['sales'].idxmax()
            if pd.notna(best_day_idx):
                best_day = daily_sales.loc[best_day_idx]
                best_sales = best_day['sales']
                best_date = best_day['date'].strftime('%b %d, %Y')
            else:
                best_sales = 0
                best_date = "N/A"
        else:
            best_sales = 0
            best_date = "N/A"
        
        st.metric(
            label="Best Day",
            value=f"${best_sales:,.0f}",
            delta=best_date
        )
    
    with col4:
        total_days = len(daily_sales)
        # Safely get date range
        if not daily_sales['date'].empty:
            min_date = daily_sales['date'].min()
            max_date = daily_sales['date'].max()
            date_range_str = f"{min_date.strftime('%b %Y')} - {max_date.strftime('%b %Y')}"
        else:
            date_range_str = "N/A"
        
        st.metric(
            label="Data Period",
            value=f"{total_days} days",
            delta=date_range_str
        )

def create_sales_trend_chart(daily_sales):
    """Create sales trend chart with seasonality"""
    # Check if data is empty
    if daily_sales.empty:
        st.warning("⚠️ No data available for the selected date range. Please adjust your date selection.")
        return None
    
    fig = make_subplots(
        rows=3, cols=1,
        subplot_titles=('Daily Sales Trend', 'Weekly Pattern', 'Monthly Pattern'),
        vertical_spacing=0.1,
        row_heights=[0.5, 0.25, 0.25]
    )
    
    # Daily sales trend
    fig.add_trace(
        go.Scatter(
            x=daily_sales['date'],
            y=daily_sales['sales'],
            mode='lines',
            name='Daily Sales',
            line=dict(color='#1f77b4', width=1)
        ),
        row=1, col=1
    )
    
    # Weekly pattern
    weekly_avg = daily_sales.groupby('day_of_week')['sales'].mean().reindex([
        'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'
    ])
    
    fig.add_trace(
        go.Bar(
            x=weekly_avg.index,
            y=weekly_avg.values,
            name='Weekly Pattern',
            marker_color='#ff7f0e'
        ),
        row=2, col=1
    )
    
    # Monthly pattern
    monthly_avg = daily_sales.groupby('month')['sales'].mean().reindex([
        'January', 'February', 'March', 'April', 'May', 'June',
        'July', 'August', 'September', 'October', 'November', 'December'
    ])
    
    fig.add_trace(
        go.Bar(
            x=monthly_avg.index,
            y=monthly_avg.values,
            name='Monthly Pattern',
            marker_color='#2ca02c'
        ),
        row=3, col=1
    )
    
    fig.update_layout(
        height=600,
        showlegend=False,
        title_text="Sales Trend Analysis",
        title_x=0.5
    )
    
    fig.update_xaxes(title_text="", row=1, col=1)
    fig.update_yaxes(title_text="Sales ($)", row=1, col=1)
    fig.update_xaxes(title_text="Day of Week", row=2, col=1)
    fig.update_yaxes(title_text="Avg Sales ($)", row=2, col=1)
    fig.update_xaxes(title_text="Month", row=3, col=1)
    fig.update_yaxes(title_text="Avg Sales ($)", row=3, col=1)
    
    return fig

def create_product_analysis(product_sales):
    """Create product performance analysis"""
    # Check if data is empty
    if product_sales.empty:
        st.warning("⚠️ No product data available for the selected date range. Please adjust your date selection.")
        return None
    
    # Product performance over time
    product_trend = product_sales.groupby(['date', 'product'])['sales'].sum().reset_index()
    
    fig = px.line(
        product_trend,
        x='date',
        y='sales',
        color='product',
        title='Product Sales Performance Over Time',
        labels={'sales': 'Sales ($)', 'date': 'Date', 'product': 'Product Category'}
    )
    
    fig.update_layout(
        height=400,
        title_x=0.5,
        xaxis_title="Date",
        yaxis_title="Sales ($)"
    )
    
    return fig

def create_customer_segment_analysis(customer_data):
    """Create customer segmentation analysis"""
    col1, col2 = st.columns(2)
    
    with col1:
        # Customer segment distribution
        segment_counts = customer_data['segment'].value_counts()
        fig1 = px.pie(
            values=segment_counts.values,
            names=segment_counts.index,
            title='Customer Segment Distribution'
        )
        fig1.update_layout(height=400, title_x=0.5)
        st.plotly_chart(fig1, use_container_width=True)
    
    with col2:
        # Income level vs average purchase
        income_purchase = customer_data.groupby('income_level')['avg_purchase'].mean()
        fig2 = px.bar(
            x=income_purchase.index,
            y=income_purchase.values,
            title='Average Purchase by Income Level',
            labels={'x': 'Income Level', 'y': 'Average Purchase ($)'}
        )
        fig2.update_layout(height=400, title_x=0.5)
        st.plotly_chart(fig2, use_container_width=True)

def create_forecast_visualization(daily_sales, forecast_periods=90):
    """Create forecasting visualization"""
    st.subheader("🔮 Sales Forecasting")
    
    # Initialize forecaster
    forecaster = SalesForecaster(daily_sales)
    
    # Create tabs for different forecasting methods
    tab1, tab2, tab3, tab4 = st.tabs(["Prophet", "SARIMA", "Machine Learning", "Ensemble"])
    
    with tab1:
        st.write("**Facebook Prophet Forecast**")
        if st.button("Generate Prophet Forecast", key="prophet_btn"):
            with st.spinner("Generating Prophet forecast..."):
                forecast = forecaster.prophet_forecast(forecast_periods)
                if forecast is not None:
                    # Create visualization
                    fig = go.Figure()
                    
                    # Historical data
                    fig.add_trace(go.Scatter(
                        x=daily_sales['date'],
                        y=daily_sales['sales'],
                        mode='lines',
                        name='Historical Sales',
                        line=dict(color='#1f77b4', width=2)
                    ))
                    
                    # Forecast
                    future_forecast = forecast[forecast['ds'] > daily_sales['date'].max()]
                    fig.add_trace(go.Scatter(
                        x=future_forecast['ds'],
                        y=future_forecast['yhat'],
                        mode='lines',
                        name='Forecast',
                        line=dict(color='#ff7f0e', width=2, dash='dash')
                    ))
                    
                    # Confidence interval
                    fig.add_trace(go.Scatter(
                        x=future_forecast['ds'].tolist() + future_forecast['ds'].tolist()[::-1],
                        y=future_forecast['yhat_upper'].tolist() + future_forecast['yhat_lower'].tolist()[::-1],
                        fill='toself',
                        fillcolor='rgba(255, 127, 14, 0.2)',
                        line=dict(color='rgba(255, 127, 14, 0)'),
                        name='Confidence Interval'
                    ))
                    
                    fig.update_layout(
                        title='Prophet Sales Forecast',
                        xaxis_title='Date',
                        yaxis_title='Sales ($)',
                        height=500,
                        title_x=0.5
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Show forecast summary
                    summary = forecaster.get_forecast_summary('prophet')
                    if summary:
                        st.write("**Forecast Summary:**")
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Avg Forecast", f"${summary['avg_forecast']:,.0f}")
                        with col2:
                            st.metric("Forecast Periods", summary['total_forecast_periods'])
                        with col3:
                            st.metric("Trend", f"${summary['trend']:,.0f}")
                else:
                    st.error("Failed to generate Prophet forecast")
    
    with tab2:
        st.write("**SARIMA Forecast**")
        if st.button("Generate SARIMA Forecast", key="sarima_btn"):
            with st.spinner("Generating SARIMA forecast..."):
                forecast = forecaster.sarima_forecast(forecast_periods)
                if forecast is not None:
                    # Create visualization
                    fig = go.Figure()
                    
                    # Historical data
                    fig.add_trace(go.Scatter(
                        x=daily_sales['date'],
                        y=daily_sales['sales'],
                        mode='lines',
                        name='Historical Sales',
                        line=dict(color='#1f77b4', width=2)
                    ))
                    
                    # Forecast
                    fig.add_trace(go.Scatter(
                        x=forecast['date'],
                        y=forecast['forecast'],
                        line=dict(color='#2ca02c', width=2, dash='dash')
                    ))
                    
                    # Confidence interval
                    fig.add_trace(go.Scatter(
                        x=forecast['date'].tolist() + forecast['date'].tolist()[::-1],
                        y=forecast['upper_ci'].tolist() + forecast['lower_ci'].tolist()[::-1],
                        fill='toself',
                        fillcolor='rgba(44, 160, 44, 0.2)',
                        line=dict(color='rgba(44, 160, 44, 0)'),
                        name='Confidence Interval'
                    ))
                    
                    fig.update_layout(
                        title='SARIMA Sales Forecast',
                        xaxis_title='Date',
                        yaxis_title='Sales ($)',
                        height=500,
                        title_x=0.5
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Show forecast summary
                    summary = forecaster.get_forecast_summary('sarima')
                    if summary:
                        st.write("**Forecast Summary:**")
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Avg Forecast", f"${summary['avg_forecast']:,.0f}")
                        with col2:
                            st.metric("Forecast Periods", summary['total_forecast_periods'])
                        with col3:
                            st.metric("Forecast Std", f"${summary['forecast_std']:,.0f}")
                else:
                    st.error("Failed to generate SARIMA forecast")
    
    with tab3:
        st.write("**Machine Learning Forecast**")
        ml_method = st.selectbox("Select ML Method:", ["random_forest", "linear"], key="ml_method")
        
        if st.button("Generate ML Forecast", key="ml_btn"):
            with st.spinner("Generating ML forecast..."):
                forecast = forecaster.ml_forecast(forecast_periods, ml_method)
                if forecast is not None:
                    # Create visualization
                    fig = go.Figure()
                    
                    # Historical data
                    fig.add_trace(go.Scatter(
                        x=daily_sales['date'],
                        y=daily_sales['sales'],
                        mode='lines',
                        name='Historical Sales',
                        line=dict(color='#1f77b4', width=2)
                    ))
                    
                    # Forecast
                    fig.add_trace(go.Scatter(
                        x=forecast['date'],
                        y=forecast['forecast'],
                        mode='lines',
                        name=f'{ml_method.replace("_", " ").title()} Forecast',
                        line=dict(color='#d62728', width=2, dash='dash')
                    ))
                    
                    # Confidence interval
                    fig.add_trace(go.Scatter(
                        x=forecast['date'].tolist() + forecast['date'].tolist()[::-1],
                        y=forecast['upper_ci'].tolist() + forecast['lower_ci'].tolist()[::-1],
                        fill='toself',
                        fillcolor='rgba(214, 39, 40, 0.2)',
                        line=dict(color='rgba(214, 39, 40, 0)'),
                        name='Confidence Interval'
                    ))
                    
                    fig.update_layout(
                        title=f'{ml_method.replace("_", " ").title()} Sales Forecast',
                        xaxis_title='Date',
                        yaxis_title='Sales ($)',
                        height=500,
                        title_x=0.5
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Show forecast summary
                    summary = forecaster.get_forecast_summary(f'ml_{ml_method}')
                    if summary:
                        st.write("**Forecast Summary:**")
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Avg Forecast", f"${summary['avg_forecast']:,.0f}")
                        with col2:
                            st.metric("Forecast Periods", summary['total_forecast_periods'])
                        with col3:
                            st.metric("Forecast Std", f"${summary['forecast_std']:,.0f}")
                else:
                    st.error("Failed to generate ML forecast")
    
    with tab4:
        st.write("**Ensemble Forecast (Combined Models)**")
        if st.button("Generate Ensemble Forecast", key="ensemble_btn"):
            with st.spinner("Generating ensemble forecast..."):
                forecast = forecaster.ensemble_forecast(forecast_periods)
                if forecast is not None:
                    # Create visualization
                    fig = go.Figure()
                    
                    # Historical data
                    fig.add_trace(go.Scatter(
                        x=daily_sales['date'],
                        y=daily_sales['sales'],
                        mode='lines',
                        name='Historical Sales',
                        line=dict(color='#1f77b4', width=2)
                    ))
                    
                    # Ensemble forecast
                    fig.add_trace(go.Scatter(
                        x=forecast['date'],
                        y=forecast['forecast'],
                        mode='lines',
                        name='Ensemble Forecast',
                        line=dict(color='#9467bd', width=3, dash='dash')
                    ))
                    
                    # Confidence interval
                    fig.add_trace(go.Scatter(
                        x=forecast['date'].tolist() + forecast['date'].tolist()[::-1],
                        y=forecast['upper_ci'].tolist() + forecast['lower_ci'].tolist()[::-1],
                        fill='toself',
                        fillcolor='rgba(148, 103, 189, 0.2)',
                        line=dict(color='rgba(148, 103, 189, 0)'),
                        name='Confidence Interval'
                    ))
                    
                    fig.update_layout(
                        title='Ensemble Sales Forecast (Combined Models)',
                        xaxis_title='Date',
                        yaxis_title='Sales ($)',
                        height=500,
                        title_x=0.5
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Show forecast summary
                    summary = forecaster.get_forecast_summary('ensemble')
                    if summary:
                        st.write("**Forecast Summary:**")
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Avg Forecast", f"${summary['avg_forecast']:,.0f}")
                        with col2:
                            st.metric("Forecast Periods", summary['total_forecast_periods'])
                        with col3:
                            st.metric("Forecast Std", f"${summary['forecast_std']:,.0f}")

def main():
    """Main dashboard function"""
    # Header
    st.markdown('<h1 class="main-header">📊 AI-Powered Sales Forecasting Dashboard</h1>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("Dashboard Controls")
    
    # Load data first
    daily_sales, product_sales, customer_data = load_data()
    
    # Get available date range from data
    min_date = daily_sales['date'].min()
    max_date = daily_sales['date'].max()
    
    # Date range selector
    st.sidebar.subheader("📅 Date Range")
    date_range = st.sidebar.date_input(
        "Select Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )
    
    # Update sidebar with actual data range
    st.sidebar.info(f"📅 Available data: {min_date.strftime('%b %d, %Y')} to {max_date.strftime('%b %d, %Y')}")
    
    # Forecast period selector
    st.sidebar.subheader("🔮 Forecast Settings")
    forecast_periods = st.sidebar.slider(
        "Forecast Periods (Days)",
        min_value=30,
        max_value=365,
        value=90,
        step=30
    )
    
    # Filter data by date range if selected
    if len(date_range) == 2:
        start_date, end_date = date_range
        daily_sales = daily_sales[
            (daily_sales['date'] >= pd.Timestamp(start_date)) &
            (daily_sales['date'] <= pd.Timestamp(end_date))
        ]
        product_sales = product_sales[
            (product_sales['date'] >= pd.Timestamp(start_date)) &
            (product_sales['date'] <= pd.Timestamp(end_date))
        ]
    
    # Check if we have data after filtering
    if daily_sales.empty:
        st.error("❌ No data available for the selected date range!")
        st.info("💡 Try selecting a different date range or check if your data covers the selected period.")
        st.stop()
    
    # Overview Metrics
    st.subheader("📈 Overview Metrics")
    create_overview_metrics(daily_sales)
    
    # Sales Trend Analysis
    st.subheader("📊 Sales Trend Analysis")
    trend_fig = create_sales_trend_chart(daily_sales)
    if trend_fig is not None:
        st.plotly_chart(trend_fig, use_container_width=True)
    
    # Product Performance
    st.subheader("🛍️ Product Performance Analysis")
    product_fig = create_product_analysis(product_sales)
    if product_fig is not None:
        st.plotly_chart(product_fig, use_container_width=True)
    
    # Customer Segmentation
    st.subheader("👥 Customer Segmentation Analysis")
    create_customer_segment_analysis(customer_data)
    
    # Forecasting Section
    create_forecast_visualization(daily_sales, forecast_periods)
    
    # Data Export
    st.subheader("💾 Data Export")
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("Export Sales Data"):
            csv = daily_sales.to_csv(index=False)
            st.download_button(
                label="Download Sales Data CSV",
                data=csv,
                file_name=f"sales_data_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv"
            )
    
    with col2:
        if st.button("Export Product Data"):
            csv = product_sales.to_csv(index=False)
            st.download_button(
                label="Download Product Data CSV",
                data=csv,
                file_name=f"product_data_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv"
            )
    
    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: #666;'>
            <p>Built with ❤️ using Streamlit, Prophet, and Scikit-learn</p>
            <p>AI-Powered Sales Forecasting Dashboard v1.0</p>
        </div>
        """,
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
