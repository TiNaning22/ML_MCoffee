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
    def forecast(product_id: int = None, forecast_days: int = 30, include_chart_data: bool = True):
        """
        Prediksi penjualan menggunakan ARIMA Time Series
        
        Args: 
            product_id: ID produk (None untuk semua produk)
            forecast_days: Jumlah hari prediksi (default 30)
            include_chart_data: Include formatted data untuk chart (default True)
        """
        try:
            # Query berbeda untuk semua produk vs produk spesifik
            if product_id is None:
                query = """
                    SELECT 
                        DATE(o.created_at) as date,
                        SUM(oi.quantity) as total_quantity
                    FROM orders o
                    JOIN order_items oi ON o.id = oi.order_id
                    JOIN products p ON oi.product_id = p.id
                    WHERE o.status = 'completed'
                    GROUP BY DATE(o.created_at)
                    ORDER BY DATE(o.created_at) ASC
                """
                product_name = "Semua Produk"
                product_unit = "Mixed"
            else:
                query = f"""
                    SELECT 
                        p.name,
                        p.unit,
                        DATE(o.created_at) as date,
                        SUM(oi.quantity) as total_quantity
                    FROM orders o
                    JOIN order_items oi ON o.id = oi.order_id
                    JOIN products p ON oi.product_id = p.id
                    WHERE o.status = 'completed' 
                      AND oi.product_id = {product_id}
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
            if product_id is not None:
                product_name = df['name'].iloc[0]
                product_unit = df['unit'].iloc[0]
            
            # Prepare time series data
            df['date'] = pd.to_datetime(df['date'])
            df_grouped = df.groupby('date')['total_quantity'].sum().reset_index()
            ts_data = df_grouped.set_index('date')['total_quantity']
            
            # Fill missing dates with 0
            date_range = pd.date_range(start=ts_data.index.min(), end=ts_data.index.max(), freq='D')
            ts_data = ts_data.reindex(date_range, fill_value=0)
            
            # Check minimum data points
            if len(ts_data) < 7:
                return {
                    "success": False,
                    "message": f"Data tidak cukup untuk prediksi (minimal 7 hari, tersedia: {len(ts_data)} hari)",
                    "data": []
                }
            
            # Fit ARIMA model
            fitted_model = None
            model_order = None
            
            for order in [(1, 1, 1), (1, 0, 1), (1, 0, 0), (0, 1, 1), (2, 1, 2)]:
                try:
                    model = ARIMA(ts_data, order=order)
                    fitted_model = model.fit()
                    model_order = order
                    break
                except:
                    continue
            
            if fitted_model is None:
                return {
                    "success": False,
                    "message": "Gagal membuat model ARIMA",
                    "data": []
                }
            
            # Make forecast
            forecast_result = fitted_model.get_forecast(steps=forecast_days)
            forecast_df = forecast_result.summary_frame()
            
            # Prepare forecast data
            forecast_data = []
            forecast_start = ts_data.index[-1] + timedelta(days=1)
            
            for i in range(forecast_days):
                forecast_date = forecast_start + timedelta(days=i)
                row = forecast_df.iloc[i]
                
                forecast_data.append({
                    "date": forecast_date.strftime('%Y-%m-%d'),
                    "predicted_quantity": round(max(0, float(row['mean'])), 2),
                    "confidence_interval_lower": round(max(0, float(row['mean_ci_lower'])), 2),
                    "confidence_interval_upper": round(float(row['mean_ci_upper']), 2)
                })
            
            # Historical data (untuk chart)
            historical_data = [
                {
                    "date": date.strftime('%Y-%m-%d'),
                    "actual_quantity": round(float(quantity), 2)
                }
                for date, quantity in ts_data.items()
            ]
            
            # Calculate historical statistics
            historical_stats = {
                "mean_daily_sales": round(float(ts_data.mean()), 2),
                "max_daily_sales": round(float(ts_data.max()), 2),
                "min_daily_sales": round(float(ts_data.min()), 2),
                "std_daily_sales": round(float(ts_data.std()), 2),
                "total_days": len(ts_data),
                "total_sales": round(float(ts_data.sum()), 2)
            }
            
            # Base response
            response = {
                "success": True,
                "message": "Prediksi tren penjualan berhasil",
                "product_info": {
                    "product_name": product_name,
                    "unit": product_unit,
                    "product_id": int(product_id) if product_id else "all"
                },
                "forecast_period": forecast_days,
                "model_info": {
                    "method": "ARIMA",
                    "order": list(model_order) if model_order else None,  # Convert tuple to list
                    "aic": round(float(fitted_model.aic), 2),
                    "bic": round(float(fitted_model.bic), 2)
                },
                "historical_stats": historical_stats,
                "data": forecast_data,  # Keep original 'data' key untuk backward compatibility
                "historical_data": historical_data,
                "forecast_data": forecast_data
            }
            
            # Add chart-ready data jika diminta
            if include_chart_data:
                # Gabungkan semua tanggal
                all_dates = [item['date'] for item in historical_data] + [item['date'] for item in forecast_data]
                
                # Historical values (null untuk forecast period)
                historical_values = [item['actual_quantity'] for item in historical_data] + [None] * forecast_days
                
                # Forecast values (null untuk historical period)
                forecast_values = [None] * len(historical_data) + [item['predicted_quantity'] for item in forecast_data]
                
                # Confidence intervals (null untuk historical period)
                confidence_upper = [None] * len(historical_data) + [item['confidence_interval_upper'] for item in forecast_data]
                confidence_lower = [None] * len(historical_data) + [item['confidence_interval_lower'] for item in forecast_data]
                
                response["chart_data"] = {
                    "labels": all_dates,
                    "datasets": {
                        "historical": historical_values,
                        "forecast": forecast_values,
                        "confidence_upper": confidence_upper,
                        "confidence_lower": confidence_lower
                    }
                }
                
                # Summary untuk total prediksi
                total_forecast = sum([item['predicted_quantity'] for item in forecast_data])
                avg_forecast = total_forecast / forecast_days
                
                response["forecast_summary"] = {
                    "total_predicted_sales": round(total_forecast, 2),
                    "average_daily_forecast": round(avg_forecast, 2),
                    "trend": "increasing" if forecast_data[-1]['predicted_quantity'] > forecast_data[0]['predicted_quantity'] else "decreasing"
                }
                
                # ANALISIS PREDIKSI
                # Hitung perubahan tren
                first_week_avg = sum([item['predicted_quantity'] for item in forecast_data[:7]]) / 7
                last_week_avg = sum([item['predicted_quantity'] for item in forecast_data[-7:]]) / 7
                trend_change_pct = ((last_week_avg - first_week_avg) / first_week_avg * 100) if first_week_avg > 0 else 0
                
                # Bandingkan dengan historis
                historical_avg = historical_stats['mean_daily_sales']
                forecast_vs_historical_pct = ((avg_forecast - historical_avg) / historical_avg * 100) if historical_avg > 0 else 0
                
                # Identifikasi peak demand
                peak_forecast = max(forecast_data, key=lambda x: x['predicted_quantity'])
                low_forecast = min(forecast_data, key=lambda x: x['predicted_quantity'])
                
                # Volatilitas prediksi
                forecast_values = [item['predicted_quantity'] for item in forecast_data]
                forecast_std = round(float(np.std(forecast_values)), 2)
                coefficient_of_variation = round((forecast_std / avg_forecast * 100) if avg_forecast > 0 else 0, 2)
                
                response["analysis"] = {
                    "trend_analysis": {
                        "direction": "positif" if trend_change_pct > 5 else "negatif" if trend_change_pct < -5 else "stabil",
                        "change_percentage": round(trend_change_pct, 2),
                        "first_week_average": round(first_week_avg, 2),
                        "last_week_average": round(last_week_avg, 2),
                        "interpretation": SalesForecastAnalyzer._get_trend_interpretation(trend_change_pct)
                    },
                    "forecast_comparison": {
                        "average_forecast": round(avg_forecast, 2),
                        "average_historical": round(historical_avg, 2),
                        "difference": round(avg_forecast - historical_avg, 2),
                        "difference_percentage": round(forecast_vs_historical_pct, 2),
                        "interpretation": f"Prediksi {'lebih tinggi' if forecast_vs_historical_pct > 0 else 'lebih rendah'} {abs(round(forecast_vs_historical_pct, 1))}% dari rata-rata historis"
                    },
                    "peak_demand": {
                        "date": peak_forecast['date'],
                        "quantity": peak_forecast['predicted_quantity'],
                        "interpretation": f"Puncak permintaan diprediksi pada {peak_forecast['date']}"
                    },
                    "low_demand": {
                        "date": low_forecast['date'],
                        "quantity": low_forecast['predicted_quantity'],
                        "interpretation": f"Permintaan terendah diprediksi pada {low_forecast['date']}"
                    },
                    "volatility": {
                        "standard_deviation": forecast_std,
                        "coefficient_of_variation": coefficient_of_variation,
                        "interpretation": SalesForecastAnalyzer._get_volatility_interpretation(coefficient_of_variation)
                    }
                }
                
                # REKOMENDASI STOK
                # Safety stock calculation (Z-score 1.65 untuk 95% service level)
                safety_stock = round(1.65 * forecast_std * np.sqrt(forecast_days), 2)
                
                # Reorder point
                avg_lead_time_days = 3  # Bisa disesuaikan
                reorder_point = round((avg_forecast * avg_lead_time_days) + safety_stock, 2)
                
                # Stok harian yang disarankan
                daily_recommended = round(avg_forecast * 1.2, 2)  # +20% buffer
                
                # Stok untuk puncak permintaan
                peak_stock = round(peak_forecast['predicted_quantity'] * 1.3, 2)  # +30% buffer untuk peak
                
                # Total stok yang dibutuhkan untuk periode forecast
                total_stock_needed = round(total_forecast * 1.15, 2)  # +15% buffer
                
                # EOQ (Economic Order Quantity) - simplified
                ordering_cost = 50000  # Bisa disesuaikan
                holding_cost_per_unit = 1000  # Bisa disesuaikan
                annual_demand = total_forecast * (365 / forecast_days)
                eoq = round(np.sqrt((2 * annual_demand * ordering_cost) / holding_cost_per_unit), 2) if holding_cost_per_unit > 0 else 0
                
                response["stock_recommendations"] = {
                    "daily_stock": {
                        "minimum": round(avg_forecast, 2),
                        "recommended": daily_recommended,
                        "buffer_percentage": 20,
                        "interpretation": f"Persediaan harian minimal {round(avg_forecast, 2)} {product_unit}, disarankan {daily_recommended} {product_unit} untuk mengantisipasi fluktuasi"
                    },
                    "peak_period_stock": {
                        "date": peak_forecast['date'],
                        "minimum": peak_forecast['predicted_quantity'],
                        "recommended": peak_stock,
                        "buffer_percentage": 30,
                        "interpretation": f"Untuk puncak permintaan ({peak_forecast['date']}), siapkan minimal {peak_stock} {product_unit}"
                    },
                    "safety_stock": {
                        "quantity": safety_stock,
                        "service_level": "95%",
                        "interpretation": f"Safety stock {safety_stock} {product_unit} untuk menjaga service level 95%"
                    },
                    "reorder_point": {
                        "quantity": reorder_point,
                        "lead_time_days": avg_lead_time_days,
                        "interpretation": f"Lakukan pemesanan ulang saat stok mencapai {reorder_point} {product_unit}"
                    },
                    "total_period_stock": {
                        "period_days": forecast_days,
                        "minimum": round(total_forecast, 2),
                        "recommended": total_stock_needed,
                        "interpretation": f"Total stok untuk {forecast_days} hari ke depan: {total_stock_needed} {product_unit}"
                    },
                    "economic_order_quantity": {
                        "quantity": eoq,
                        "interpretation": f"Optimal order quantity: {eoq} {product_unit} per pemesanan untuk efisiensi biaya"
                    },
                    "risk_assessment": SalesForecastAnalyzer._get_risk_assessment(coefficient_of_variation, forecast_vs_historical_pct)
                }
            
            return response
            
        except Exception as e:
            import traceback
            return {
                "success": False,
                "message": f"Error: {str(e)}",
                "debug": traceback.format_exc(),
                "data": []
            }
    
    @staticmethod
    def _get_trend_interpretation(trend_change_pct: float) -> str:
        """Interpretasi perubahan tren"""
        if trend_change_pct > 15:
            return "Tren naik signifikan - Permintaan meningkat tajam, siapkan stok lebih banyak"
        elif trend_change_pct > 5:
            return "Tren naik moderat - Permintaan meningkat, tingkatkan stok secara bertahap"
        elif trend_change_pct > -5:
            return "Tren stabil - Permintaan relatif konstan, pertahankan stok normal"
        elif trend_change_pct > -15:
            return "Tren turun moderat - Permintaan menurun, kurangi stok untuk menghindari overstock"
        else:
            return "Tren turun signifikan - Permintaan menurun tajam, kurangi stok secara agresif"
    
    @staticmethod
    def _get_volatility_interpretation(cv: float) -> str:
        """Interpretasi volatilitas berdasarkan Coefficient of Variation"""
        if cv < 15:
            return "Volatilitas rendah - Permintaan stabil dan dapat diprediksi"
        elif cv < 30:
            return "Volatilitas sedang - Permintaan cukup stabil dengan fluktuasi normal"
        elif cv < 50:
            return "Volatilitas tinggi - Permintaan berfluktuasi, pertimbangkan safety stock lebih tinggi"
        else:
            return "Volatilitas sangat tinggi - Permintaan sangat tidak menentu, gunakan strategi stok fleksibel"
    
    @staticmethod
    def _get_risk_assessment(cv: float, forecast_vs_historical: float) -> dict:
        """Penilaian risiko inventory"""
        risk_level = "rendah"
        risk_factors = []
        recommendations = []
        
        # Assess volatility risk
        if cv > 30:
            risk_level = "tinggi" if cv > 50 else "sedang"
            risk_factors.append("Volatilitas permintaan tinggi")
            recommendations.append("Tingkatkan safety stock hingga 25-30%")
        
        # Assess forecast deviation risk
        if abs(forecast_vs_historical) > 20:
            if risk_level == "rendah":
                risk_level = "sedang"
            risk_factors.append(f"Prediksi berbeda {abs(round(forecast_vs_historical, 1))}% dari historis")
            
            if forecast_vs_historical > 20:
                recommendations.append("Antisipasi lonjakan permintaan dengan buffer stock ekstra")
            else:
                recommendations.append("Permintaan diprediksi turun, pertimbangkan promosi untuk menjaga penjualan")
        
        if not risk_factors:
            risk_factors.append("Permintaan stabil dan dapat diprediksi")
            recommendations.append("Pertahankan level stok normal dengan safety stock standar")
        
        return {
            "level": risk_level,
            "factors": risk_factors,
            "recommendations": recommendations
        }