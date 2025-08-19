"""
Forecasting Models for AI-Powered Sales Forecasting Dashboard
Implements multiple time series forecasting approaches
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Prophet for time series forecasting
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False
    print("Prophet not available. Install with: pip install prophet")

# Statsmodels for SARIMA
try:
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from statsmodels.tsa.seasonal import seasonal_decompose
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False
    print("Statsmodels not available. Install with: pip install statsmodels")

# Scikit-learn for ML models
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Statsmodels for SARIMA
try:
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from statsmodels.tsa.seasonal import seasonal_decompose
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False
    print("Statsmodels not available. Install with: pip install statsmodels")

class SalesForecaster:
    """Main forecasting class that implements multiple forecasting methods"""
    
    def __init__(self, data, target_col='sales', date_col='date'):
        """
        Initialize forecaster with data
        
        Args:
            data: DataFrame with sales data
            target_col: Column name for target variable
            date_col: Column name for date
        """
        self.data = data.copy()
        self.target_col = target_col
        self.date_col = date_col
        
        # Ensure date column is datetime
        self.data[date_col] = pd.to_datetime(self.data[date_col])
        self.data = self.data.sort_values(date_col).reset_index(drop=True)
        
        # Prepare features
        self._prepare_features()
        
        # Initialize models
        self.models = {}
        self.forecasts = {}
        
    def _prepare_features(self):
        """Prepare features for ML models"""
        df = self.data.copy()
        
        # Time-based features
        df['year'] = df[self.date_col].dt.year
        df['month'] = df[self.date_col].dt.month
        df['day_of_week'] = df[self.date_col].dt.dayofweek
        df['day_of_year'] = df[self.date_col].dt.dayofyear
        df['quarter'] = df[self.date_col].dt.quarter
        df['is_weekend'] = df[self.date_col].dt.dayofweek >= 5
        
        # Lag features
        for lag in [1, 7, 14, 30]:
            df[f'lag_{lag}'] = df[self.target_col].shift(lag)
        
        # Rolling statistics
        for window in [7, 14, 30]:
            df[f'rolling_mean_{window}'] = df[self.target_col].rolling(window=window).mean()
            df[f'rolling_std_{window}'] = df[self.target_col].rolling(window=window).std()
        
        # Seasonal features
        df['sin_month'] = np.sin(2 * np.pi * df['month'] / 12)
        df['cos_month'] = np.cos(2 * np.pi * df['month'] / 12)
        df['sin_day_of_year'] = np.sin(2 * np.pi * df['day_of_year'] / 365.25)
        df['cos_day_of_year'] = np.cos(2 * np.pi * df['day_of_year'] / 365.25)
        
        self.feature_df = df.dropna()
        
    def prophet_forecast(self, periods=90, confidence_interval=0.95):
        """Forecast using Facebook Prophet"""
        if not PROPHET_AVAILABLE:
            print("Prophet not available. Skipping Prophet forecast.")
            return None
            
        try:
            # Prepare data for Prophet
            prophet_data = self.data[[self.date_col, self.target_col]].copy()
            prophet_data.columns = ['ds', 'y']
            
            # Initialize and fit Prophet model
            model = Prophet(
                yearly_seasonality=True,
                weekly_seasonality=True,
                daily_seasonality=False,
                seasonality_mode='multiplicative',
                interval_width=confidence_interval
            )
            
            # Add custom seasonalities
            model.add_seasonality(name='monthly', period=30.5, fourier_order=5)
            model.add_seasonality(name='quarterly', period=91.25, fourier_order=8)
            
            # Fit model
            model.fit(prophet_data)
            
            # Make forecast
            future = model.make_future_dataframe(periods=periods)
            forecast = model.predict(future)
            
            # Store model and forecast
            self.models['prophet'] = model
            self.forecasts['prophet'] = forecast
            
            return forecast
            
        except Exception as e:
            print(f"Prophet forecast failed: {e}")
            return None
    
    def sarima_forecast(self, periods=90, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12)):
        """Forecast using SARIMA model"""
        if not STATSMODELS_AVAILABLE:
            print("Statsmodels not available. Skipping SARIMA forecast.")
            return None
            
        try:
            # Prepare data for SARIMA
            ts_data = self.data.set_index(self.date_col)[self.target_col]
            
            # Fit SARIMA model
            model = SARIMAX(
                ts_data,
                order=order,
                seasonal_order=seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False
            )
            
            fitted_model = model.fit(disp=False)
            
            # Make forecast
            forecast = fitted_model.forecast(steps=periods)
            
            # Create forecast DataFrame
            last_date = self.data[self.date_col].max()
            forecast_dates = pd.date_range(
                start=last_date + timedelta(days=1),
                periods=periods,
                freq='D'
            )
            
            forecast_df = pd.DataFrame({
                'date': forecast_dates,
                'forecast': forecast.values,
                'lower_ci': forecast.values * 0.9,  # Simple confidence interval
                'upper_ci': forecast.values * 1.1
            })
            
            # Store model and forecast
            self.models['sarima'] = fitted_model
            self.forecasts['sarima'] = forecast_df
            
            return forecast_df
            
        except Exception as e:
            print(f"SARIMA forecast failed: {e}")
            return None
    
    def ml_forecast(self, periods=90, method='random_forest'):
        """Forecast using machine learning models"""
        try:
            # Prepare features and target
            feature_cols = [col for col in self.feature_df.columns 
                          if col not in [self.date_col, self.target_col]]
            
            X = self.feature_df[feature_cols]
            y = self.feature_df[self.target_col]
            
            # Split data (use last 20% for validation)
            split_idx = int(len(X) * 0.8)
            X_train, X_val = X[:split_idx], X[split_idx:]
            y_train, y_val = y[:split_idx], y[split_idx:]
            
            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_val_scaled = scaler.transform(X_val)
            
            # Train model
            if method == 'random_forest':
                model = RandomForestRegressor(n_estimators=100, random_state=42)
            elif method == 'linear':
                model = LinearRegression()
            else:
                raise ValueError(f"Unknown method: {method}")
            
            model.fit(X_train_scaled, y_train)
            
            # Evaluate model
            y_pred_val = model.predict(X_val_scaled)
            mae = mean_absolute_error(y_val, y_pred_val)
            rmse = np.sqrt(mean_squared_error(y_val, y_pred_val))
            r2 = r2_score(y_val, y_pred_val)
            
            print(f"{method.upper()} Model Performance:")
            print(f"MAE: ${mae:.2f}")
            print(f"RMSE: ${rmse:.2f}")
            print(f"R²: {r2:.3f}")
            
            # Generate future features for forecasting
            last_row = self.feature_df.iloc[-1:].copy()
            future_features = []
            
            for i in range(periods):
                # Create next date
                next_date = last_row[self.date_col].iloc[0] + timedelta(days=i+1)
                
                # Create feature row
                feature_row = last_row.copy()
                feature_row[self.date_col] = next_date
                
                # Update time-based features
                feature_row['year'] = next_date.year
                feature_row['month'] = next_date.month
                feature_row['day_of_week'] = next_date.dayofweek
                feature_row['day_of_year'] = next_date.dayofyear
                feature_row['quarter'] = next_date.quarter
                feature_row['is_weekend'] = next_date.dayofweek >= 5
                
                # Update seasonal features
                feature_row['sin_month'] = np.sin(2 * np.pi * next_date.month / 12)
                feature_row['cos_month'] = np.cos(2 * np.pi * next_date.month / 12)
                feature_row['sin_day_of_year'] = np.sin(2 * np.pi * next_date.dayofyear / 365.25)
                feature_row['cos_day_of_year'] = np.cos(2 * np.pi * next_date.dayofyear / 365.25)
                
                # Update lag features (use actual values for first few periods)
                if i < 30:
                    feature_row['lag_1'] = self.data[self.target_col].iloc[-1] if i == 0 else future_features[-1]['forecast']
                    feature_row['lag_7'] = self.data[self.target_col].iloc[-7] if i < 7 else future_features[i-7]['forecast']
                    feature_row['lag_14'] = self.data[self.target_col].iloc[-14] if i < 14 else future_features[i-14]['forecast']
                    feature_row['lag_30'] = self.data[self.target_col].iloc[-30] if i < 30 else future_features[i-30]['forecast']
                
                # Update rolling statistics
                if i < 30:
                    feature_row['rolling_mean_7'] = self.data[self.target_col].iloc[-7:].mean() if i < 7 else np.mean([f['forecast'] for f in future_features[i-7:i]])
                    feature_row['rolling_mean_14'] = self.data[self.target_col].iloc[-14:].mean() if i < 14 else np.mean([f['forecast'] for f in future_features[i-14:i]])
                    feature_row['rolling_mean_30'] = self.data[self.target_col].iloc[-30:].mean() if i < 30 else np.mean([f['forecast'] for f in future_features[i-30:i]])
                
                future_features.append(feature_row)
            
            # Make predictions
            future_df = pd.concat(future_features, ignore_index=True)
            X_future = future_df[feature_cols]
            X_future_scaled = scaler.transform(X_future)
            
            predictions = model.predict(X_future_scaled)
            
            # Create forecast DataFrame
            forecast_df = pd.DataFrame({
                'date': future_df[self.date_col],
                'forecast': predictions,
                'lower_ci': predictions * 0.9,
                'upper_ci': predictions * 1.1
            })
            
            # Store model and forecast
            self.models[f'ml_{method}'] = {
                'model': model,
                'scaler': scaler,
                'feature_cols': feature_cols
            }
            self.forecasts[f'ml_{method}'] = forecast_df
            
            return forecast_df
            
        except Exception as e:
            print(f"ML forecast failed: {e}")
            return None
    
    def ensemble_forecast(self, periods=90, methods=['prophet', 'sarima', 'ml_random_forest']):
        """Create ensemble forecast from multiple models"""
        forecasts = {}
        
        # Get forecasts from each method
        for method in methods:
            if method == 'prophet':
                forecast = self.prophet_forecast(periods)
                if forecast is not None:
                    forecasts['prophet'] = forecast
            elif method == 'sarima':
                forecast = self.sarima_forecast(periods)
                if forecast is not None:
                    forecasts['sarima'] = forecast
            elif method.startswith('ml_'):
                ml_method = method.split('_', 1)[1]
                forecast = self.ml_forecast(periods, ml_method)
                if forecast is not None:
                    forecasts[method] = forecast
        
        if not forecasts:
            print("No forecasts available for ensemble")
            return None
        
        # Combine forecasts (simple average)
        ensemble_data = []
        for date in forecasts[list(forecasts.keys())[0]]['date']:
            forecasts_for_date = []
            for method, forecast_df in forecasts.items():
                if method == 'prophet':
                    # Prophet uses 'ds' column
                    row = forecast_df[forecast_df['ds'] == date]
                    if not row.empty:
                        forecasts_for_date.append(row['yhat'].iloc[0])
                else:
                    # Other methods use 'date' column
                    row = forecast_df[forecast_df['date'] == date]
                    if not row.empty:
                        forecasts_for_date.append(row['forecast'].iloc[0])
            
            if forecasts_for_date:
                ensemble_data.append({
                    'date': date,
                    'forecast': np.mean(forecasts_for_date),
                    'std': np.std(forecasts_for_date),
                    'lower_ci': np.mean(forecasts_for_date) - 1.96 * np.std(forecasts_for_date),
                    'upper_ci': np.mean(forecasts_for_date) + 1.96 * np.std(forecasts_for_date)
                })
        
        ensemble_df = pd.DataFrame(ensemble_data)
        self.forecasts['ensemble'] = ensemble_df
        
        return ensemble_df
    
    def get_model_performance(self):
        """Get performance metrics for all models"""
        performance = {}
        
        for method, forecast in self.forecasts.items():
            if method == 'prophet':
                # Prophet performance metrics
                actual = self.data[self.target_col].values
                predicted = forecast['yhat'].values[:len(actual)]
                
                if len(predicted) == len(actual):
                    mae = mean_absolute_error(actual, predicted)
                    rmse = np.sqrt(mean_squared_error(actual, predicted))
                    r2 = r2_score(actual, predicted)
                    
                    performance[method] = {
                        'MAE': mae,
                        'RMSE': rmse,
                        'R²': r2
                    }
            
            elif method.startswith('ml_'):
                # ML model performance already calculated
                continue
                
            else:
                # For other models, calculate performance if we have actual vs predicted
                if 'forecast' in forecast.columns:
                    # This is a future forecast, not historical
                    continue
        
        return performance
    
    def get_forecast_summary(self, method='ensemble'):
        """Get summary statistics for a specific forecast method"""
        if method not in self.forecasts:
            print(f"Forecast method '{method}' not found")
            return None
        
        forecast = self.forecasts[method]
        
        if method == 'prophet':
            # Prophet forecast summary
            future_forecast = forecast[forecast['ds'] > self.data[self.date_col].max()]
            summary = {
                'total_forecast_periods': len(future_forecast),
                'avg_forecast': future_forecast['yhat'].mean(),
                'min_forecast': future_forecast['yhat'].min(),
                'max_forecast': future_forecast['yhat'].max(),
                'forecast_std': future_forecast['yhat'].std(),
                'trend': future_forecast['trend'].iloc[-1] - future_forecast['trend'].iloc[0]
            }
        else:
            # Other forecast methods
            summary = {
                'total_forecast_periods': len(forecast),
                'avg_forecast': forecast['forecast'].mean(),
                'min_forecast': forecast['forecast'].min(),
                'max_forecast': forecast['forecast'].max(),
                'forecast_std': forecast['forecast'].std()
            }
        
        return summary
