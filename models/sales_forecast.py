import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from db.connection import DatabaseConnection
from config import Config
from datetime import datetime, timedelta
import warnings
import logging

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)

class SalesForecastAnalyzer:
    
    # Minimum data points required for reliable forecasting
    MIN_DATA_POINTS = 14  # 2 weeks minimum
    
    @staticmethod
    def _select_best_arima_order(ts_data, max_p=3, max_d=2, max_q=3):
        """
        Automatically select best ARIMA order using AIC criterion
        """
        best_aic = float('inf')
        best_order = (1, 1, 1)
        
        for p in range(max_p + 1):
            for d in range(max_d + 1):
                for q in range(max_q + 1):
                    try:
                        model = ARIMA(ts_data, order=(p, d, q))
                        fitted = model.fit()
                        if fitted.aic < best_aic:
                            best_aic = fitted.aic
                            best_order = (p, d, q)
                    except:
                        continue
        
        return best_order
    
    @staticmethod
    def _calculate_forecast_accuracy(ts_data, fitted_model, test_size=7):
        """
        Calculate MAPE (Mean Absolute Percentage Error) for model validation
        """
        if len(ts_data) < test_size + 7:
            return None
        
        train = ts_data[:-test_size]
        test = ts_data[-test_size:]
        
        try:
            # Refit on training data
            model = ARIMA(train, order=fitted_model.model_orders['order'])
            fit = model.fit()
            
            # Predict test period
            pred = fit.forecast(steps=test_size)
            
            # Calculate MAPE
            actual = test.values
            predicted = pred.values
            
            # Avoid division by zero
            mask = actual != 0
            if mask.sum() == 0:
                return None
            
            mape = np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100
            return round(float(mape), 2)
        except:
            return None
    
    @staticmethod
    def _detect_seasonality(ts_data):
        """
        Detect weekly seasonality pattern
        """
        if len(ts_data) < 21:  # Need at least 3 weeks
            return False, None
        
        # Calculate day-of-week average
        df_temp = pd.DataFrame({
            'value': ts_data.values,
            'dow': ts_data.index.dayofweek
        })
        
        dow_avg = df_temp.groupby('dow')['value'].mean()
        
        # Check if variance is significant
        if dow_avg.std() / (dow_avg.mean() + 1e-6) > 0.3:  # CV > 30%
            return True, dow_avg.to_dict()
        
        return False, None
    
    @staticmethod
    def _generate_inventory_recommendations(forecast_data, historical_stats, product_unit):
        """
        Generate actionable inventory recommendations
        """
        recommendations = []
        
        # Calculate weekly forecast
        weekly_forecast = sum([day['predicted_quantity'] for day in forecast_data[:7]])
        weekly_avg_historical = historical_stats['mean_daily_sales'] * 7
        
        # Trend detection
        if weekly_forecast > weekly_avg_historical * 1.2:
            trend = "INCREASING"
            recommendations.append({
                "type": "STOCK_UP",
                "priority": "HIGH",
                "message": f"Prediksi menunjukkan peningkatan demand 20%+",
                "action": f"Tambah stok minggu depan: {round(weekly_forecast)} {product_unit}",
                "reasoning": "Antisipasi lonjakan penjualan"
            })
        elif weekly_forecast < weekly_avg_historical * 0.8:
            trend = "DECREASING"
            recommendations.append({
                "type": "REDUCE_STOCK",
                "priority": "MEDIUM",
                "message": f"Prediksi menunjukkan penurunan demand 20%+",
                "action": f"Kurangi stok minggu depan: {round(weekly_forecast)} {product_unit}",
                "reasoning": "Hindari overstock dan waste"
            })
        else:
            trend = "STABLE"
            recommendations.append({
                "type": "MAINTAIN",
                "priority": "LOW",
                "message": "Demand relatif stabil",
                "action": f"Maintain stok: {round(weekly_avg_historical)} {product_unit}/minggu",
                "reasoning": "Pola penjualan konsisten"
            })
        
        # Peak day recommendation
        forecast_df = pd.DataFrame(forecast_data)
        forecast_df['date'] = pd.to_datetime(forecast_df['date'])
        forecast_df['day_name'] = forecast_df['date'].dt.day_name()
        
        peak_day = forecast_df.loc[forecast_df['predicted_quantity'].idxmax()]
        recommendations.append({
            "type": "PEAK_PREPARATION",
            "priority": "HIGH",
            "message": f"Peak demand diprediksi: {peak_day['day_name']} ({peak_day['date']})",
            "action": f"Siapkan {round(peak_day['predicted_quantity'])} {product_unit}",
            "reasoning": "Pastikan stock cukup di hari tersibuk"
        })
        
        return {
            "trend": trend,
            "recommendations": recommendations
        }
    
    @staticmethod
    def forecast(product_id: int = None, forecast_days: int = 30, use_seasonality: bool = True):
        """
        Prediksi penjualan menggunakan ARIMA/SARIMA Time Series
        
        Args: 
            product_id: ID produk (None untuk semua produk)
            forecast_days: Jumlah hari prediksi (default 30, max 90)
            use_seasonality: Gunakan SARIMA untuk seasonal pattern (default True)
        """
        try:
            logger.info(f"Starting forecast for product_id={product_id}, days={forecast_days}")
            
            # Validate inputs
            if forecast_days > 90:
                return {
                    "success": False,
                    "message": "Forecast days maksimal 90 hari untuk akurasi optimal",
                    "data": []
                }
            
            # Query untuk mendapatkan data penjualan harian
            if product_id:
                query = f"""
                    SELECT 
                        p.id as product_id,
                        p.name as product_name,
                        p.unit,
                        DATE(o.created_at) as date,
                        SUM(oi.quantity) as total_quantity
                    FROM orders o
                    JOIN order_items oi ON o.id = oi.order_id
                    JOIN products p ON oi.product_id = p.id
                    WHERE o.status = 'completed' 
                        AND p.id = {product_id}
                    GROUP BY p.id, p.name, p.unit, DATE(o.created_at)
                    ORDER BY DATE(o.created_at) ASC
                """
            else:
                # Aggregate all products
                query = f"""
                    SELECT 
                        'All Products' as product_name,
                        'items' as unit,
                        DATE(o.created_at) as date,
                        SUM(oi.quantity) as total_quantity
                    FROM orders o
                    JOIN order_items oi ON o.id = oi.order_id
                    JOIN products p ON oi.product_id = p.id
                    WHERE o.status = 'completed'
                    GROUP BY DATE(o.created_at)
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
            product_name = df['product_name'].iloc[0] if 'product_name' in df else df['name'].iloc[0]
            product_unit = df['unit'].iloc[0]
            
            # Prepare time series data
            df['date'] = pd.to_datetime(df['date'])
            
            # Aggregate by date to handle any duplicates
            df_grouped = df.groupby('date')['total_quantity'].sum().reset_index()
            ts_data = df_grouped.set_index('date')['total_quantity']
            
            # Fill missing dates with 0
            date_range = pd.date_range(start=ts_data.index.min(), end=ts_data.index.max(), freq='D')
            ts_data = ts_data.reindex(date_range, fill_value=0)
            
            logger.info(f"Time series data points: {len(ts_data)}")
            
            # Check if we have enough data points
            if len(ts_data) < SalesForecastAnalyzer.MIN_DATA_POINTS:
                return {
                    "success": False,
                    "message": f"Data tidak cukup untuk prediksi (minimal {SalesForecastAnalyzer.MIN_DATA_POINTS} hari, tersedia: {len(ts_data)} hari)",
                    "suggestion": f"Butuh {SalesForecastAnalyzer.MIN_DATA_POINTS - len(ts_data)} hari data lagi",
                    "data": []
                }
            
            # Detect seasonality
            has_seasonality, seasonal_pattern = SalesForecastAnalyzer._detect_seasonality(ts_data)
            logger.info(f"Seasonality detected: {has_seasonality}")
            
            # Fit model
            try:
                if use_seasonality and has_seasonality and len(ts_data) >= 21:
                    # Use SARIMA with weekly seasonality
                    logger.info("Fitting SARIMA model...")
                    model = SARIMAX(ts_data, 
                                   order=(1, 1, 1), 
                                   seasonal_order=(1, 1, 1, 7),
                                   enforce_stationarity=False,
                                   enforce_invertibility=False)
                    fitted_model = model.fit(disp=False)
                    model_type = "SARIMA"
                else:
                    # Use ARIMA with auto order selection
                    logger.info("Fitting ARIMA model...")
                    best_order = SalesForecastAnalyzer._select_best_arima_order(ts_data)
                    logger.info(f"Best ARIMA order: {best_order}")
                    
                    model = ARIMA(ts_data, order=best_order)
                    fitted_model = model.fit()
                    model_type = "ARIMA"
                    
            except Exception as e:
                logger.warning(f"Advanced model failed, using simple ARIMA: {e}")
                # Fallback to simple model
                model = ARIMA(ts_data, order=(1, 1, 1))
                fitted_model = model.fit()
                model_type = "ARIMA (Fallback)"
            
            # Calculate accuracy
            mape = SalesForecastAnalyzer._calculate_forecast_accuracy(ts_data, fitted_model)
            
            # Make forecast
            forecast_result = fitted_model.get_forecast(steps=forecast_days)
            forecast_df = forecast_result.summary_frame()
            
            # Prepare result
            result = []
            forecast_start = ts_data.index[-1] + timedelta(days=1)
            
            for i in range(forecast_days):
                forecast_date = forecast_start + timedelta(days=i)
                row = forecast_df.iloc[i]
                
                # Ensure non-negative predictions
                predicted = max(0, float(row['mean']))
                lower = max(0, float(row['mean_ci_lower']))
                upper = max(0, float(row['mean_ci_upper']))
                
                result.append({
                    "date": forecast_date.strftime('%Y-%m-%d'),
                    "day_name": forecast_date.strftime('%A'),
                    "predicted_quantity": round(predicted, 2),
                    "confidence_interval_lower": round(lower, 2),
                    "confidence_interval_upper": round(upper, 2),
                    "confidence_width": round(upper - lower, 2)
                })
            
            # Calculate historical statistics
            historical_stats = {
                "mean_daily_sales": round(float(ts_data.mean()), 2),
                "median_daily_sales": round(float(ts_data.median()), 2),
                "std_daily_sales": round(float(ts_data.std()), 2),
                "max_daily_sales": round(float(ts_data.max()), 2),
                "min_daily_sales": round(float(ts_data.min()), 2),
                "total_days": len(ts_data),
                "data_start_date": ts_data.index.min().strftime('%Y-%m-%d'),
                "data_end_date": ts_data.index.max().strftime('%Y-%m-%d')
            }
            
            # Generate recommendations
            inventory_rec = SalesForecastAnalyzer._generate_inventory_recommendations(
                result, historical_stats, product_unit
            )
            
            # Model quality assessment
            quality = "EXCELLENT" if mape and mape < 10 else \
                     "GOOD" if mape and mape < 20 else \
                     "FAIR" if mape and mape < 30 else \
                     "POOR" if mape else "UNKNOWN"
            
            response = {
                "success": True,
                "message": "Prediksi tren penjualan berhasil",
                "product_info": {
                    "product_name": product_name,
                    "unit": product_unit,
                    "product_id": int(product_id) if product_id else None
                },
                "forecast_period": {
                    "days": forecast_days,
                    "start_date": result[0]['date'],
                    "end_date": result[-1]['date']
                },
                "model_info": {
                    "method": model_type,
                    "aic": round(float(fitted_model.aic), 2),
                    "bic": round(float(fitted_model.bic), 2),
                    "accuracy_mape": mape,
                    "quality": quality,
                    "has_seasonality": has_seasonality
                },
                "historical_stats": historical_stats,
                "forecast_data": result,
                "inventory_recommendations": inventory_rec
            }
            
            # Add seasonal pattern if detected
            if has_seasonality and seasonal_pattern:
                day_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
                response["seasonal_pattern"] = {
                    day_names[k]: round(v, 2) for k, v in seasonal_pattern.items()
                }
            
            logger.info(f"Forecast completed successfully. Quality: {quality}")
            return response
            
        except Exception as e:
            import traceback
            logger.error(f"Forecast error: {str(e)}", exc_info=True)
            return {
                "success": False,
                "message": f"Error: {str(e)}",
                "debug": traceback.format_exc(),
                "data": []
            }