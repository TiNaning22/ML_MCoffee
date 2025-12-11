import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from db.connection import DatabaseConnection
from config import Config
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings('ignore')

class SalesForecastAnalyzer:
    @staticmethod
    def forecast(product_id: int = None, forecast_days: int = 30):
        """
        Prediksi penjualan menggunakan ARIMA Time Series
        
        Args: 
            product_id: ID produk (None untuk semua produk)
            forecast_days: Jumlah hari prediksi (default 30)
        """
        try:
            # Query untuk mendapatkan data penjualan harian
            product_filter = f"AND oi.product_id = {product_id}" if product_id else ""
            
            query = f"""
                SELECT 
                    p.name,
                    p.unit,
                    DATE(o.created_at) as date,
                    SUM(oi.quantity) as total_quantity
                FROM orders o
                JOIN order_items oi ON o.id = oi.order_id
                JOIN products p ON oi.product_id = p.id
                WHERE o.status = 'completed' {product_filter}
                GROUP BY p.name, p.unit, DATE(o.created_at)
                ORDER BY DATE(o.created_at) ASC
            """
            
            df = DatabaseConnection.fetch_df(query)
            
            if df.empty:
                return {
                    "success": False,
                    "message": "Tidak ada data penjualan untuk produk ini",
                    "data": []
                }
            
            # Get product info
            product_name = df['name'].iloc[0]
            product_unit = df['unit'].iloc[0]
            
            # Prepare time series data
            df['date'] = pd.to_datetime(df['date'])
            
            # FIX: Aggregate by date to handle duplicates (sum quantities per date)
            df_grouped = df.groupby('date')['total_quantity'].sum().reset_index()
            ts_data = df_grouped.set_index('date')['total_quantity']
            
            # Fill missing dates with 0
            date_range = pd.date_range(start=ts_data.index.min(), end=ts_data.index.max(), freq='D')
            ts_data = ts_data.reindex(date_range, fill_value=0)
            
            # Check if we have enough data points
            if len(ts_data) < 7:
                return {
                    "success": False,
                    "message": f"Data tidak cukup untuk prediksi (minimal 7 hari, tersedia: {len(ts_data)} hari)",
                    "data": []
                }
            
            # Fit ARIMA model
            try:
                # Auto ARIMA detection (p,d,q)
                model = ARIMA(ts_data, order=(1, 1, 1))
                fitted_model = model.fit()
            except:
                # Fallback ke order yang lebih simple
                try:
                    model = ARIMA(ts_data, order=(1, 0, 0))
                    fitted_model = model.fit()
                except:
                    # Last resort: simple moving average approach
                    model = ARIMA(ts_data, order=(0, 1, 1))
                    fitted_model = model.fit()
            
            # Make forecast
            forecast_result = fitted_model.get_forecast(steps=forecast_days)
            forecast_df = forecast_result.summary_frame()
            
            # Prepare result
            result = []
            forecast_start = ts_data.index[-1] + timedelta(days=1)
            
            for i in range(forecast_days):
                forecast_date = forecast_start + timedelta(days=i)
                row = forecast_df.iloc[i]
                
                result.append({
                    "date": forecast_date.strftime('%Y-%m-%d'),
                    "predicted_quantity": round(max(0, float(row['mean'])), 2),
                    "confidence_interval_lower": round(max(0, float(row['mean_ci_lower'])), 2),
                    "confidence_interval_upper": round(float(row['mean_ci_upper']), 2)
                })
            
            # Calculate historical statistics
            historical_stats = {
                "mean_daily_sales": round(float(ts_data.mean()), 2),
                "max_daily_sales": round(float(ts_data.max()), 2),
                "min_daily_sales": round(float(ts_data.min()), 2),
                "total_days": len(ts_data)
            }
            
            return {
                "success": True,
                "message": "Prediksi tren penjualan berhasil",
                "product_info": {
                    "product_name": product_name,
                    "unit": product_unit,
                    "product_id": int(product_id) if product_id else None
                },
                "forecast_period": forecast_days,
                "model_info": {
                    "method": "ARIMA",
                    "aic": round(float(fitted_model.aic), 2),
                    "bic": round(float(fitted_model.bic), 2)
                },
                "historical_stats": historical_stats,
                "data": result
            }
            
        except Exception as e:
            import traceback
            return {
                "success": False,
                "message": f"Error: {str(e)}",
                "debug": traceback.format_exc(),
                "data": []
            }