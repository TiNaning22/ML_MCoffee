import pandas as pd
from db.connection import DatabaseConnection
from config import Config
from datetime import datetime, timedelta
import time
import logging

logger = logging.getLogger(__name__)

class FavoriteMenuAnalyzer:
    
    @staticmethod
    def get_available_date_range():
        """
        Ambil date range yang ada di database
        """
        try:
            query = """
                SELECT 
                    MIN(DATE(o.created_at)) as min_date,
                    MAX(DATE(o.created_at)) as max_date,
                    COUNT(DISTINCT o.id) as total_orders
                FROM orders o
                INNER JOIN order_items oi ON o.id = oi.order_id
                WHERE o.status = 'completed'
            """
            df = DatabaseConnection.fetch_df(query)

            logger.info(f"DataFrame columns: {df.columns.tolist()}")
            logger.info(f"DataFrame dtypes: {df.dtypes.to_dict()}")
            logger.info(f"DataFrame shape: {df.shape}")
            logger.info(f"First row: {df.head(1).to_dict('records')}")
            
            # Gunakan to_dict() untuk akses yang lebih aman
            if not df.empty:
                row = df.to_dict('records')[0]
                if row.get('min_date') is not None:
                    return {
                        "min_date": str(row['min_date']),
                        "max_date": str(row['max_date']),
                        "total_orders": int(row['total_orders'])
                    }
            return None
        except Exception as e:
            logger.error(f"Error getting date range: {e}", exc_info=True)
            return None
    
    @staticmethod
    def analyze(start_date: str = None, end_date: str = None):
        """
        Analisis menu favorit berdasarkan frekuensi pembelian dan revenue
        
        Args:
            start_date: Format YYYY-MM-DD (optional, akan auto-detect jika None)
            end_date: Format YYYY-MM-DD (optional, akan auto-detect jika None)
        """
        start_time = time.time()
        
        try:
            # ===== AUTO-DETECT DATE RANGE =====
            if start_date is None or end_date is None:
                logger.info("Auto-detecting date range from database...")
                date_info = FavoriteMenuAnalyzer.get_available_date_range()
                
                if date_info is None:
                    return {
                        "success": False,
                        "message": "Tidak ada data transaksi completed dengan order items di database",
                        "suggestion": "Pastikan ada orders dengan status 'completed' yang memiliki order_items",
                        "data": []
                    }
                
                start_date = date_info['min_date']
                end_date = date_info['max_date']
                logger.info(f"Auto-detected range: {start_date} to {end_date}")
            
            logger.info(f"Starting favorite menu analysis: {start_date} to {end_date}")
            
            # ===== VALIDATE DATE RANGE =====
            try:
                start = datetime.strptime(start_date, '%Y-%m-%d')
                end = datetime.strptime(end_date, '%Y-%m-%d')
                
                if start > end:
                    return {
                        "success": False,
                        "message": "start_date tidak boleh lebih besar dari end_date",
                        "data": []
                    }
            except ValueError as ve:
                return {
                    "success": False,
                    "message": f"Format tanggal salah. Gunakan YYYY-MM-DD. Error: {ve}",
                    "data": []
                }
            
            # ===== QUERY DATABASE =====
            query_time = time.time()
            
            query = f"""
                SELECT 
                    p.id,
                    p.name,
                    c.name as category,
                    SUM(oi.quantity) as total_sold,
                    SUM(oi.subtotal) as revenue,
                    COUNT(DISTINCT o.id) as order_count
                FROM orders o
                INNER JOIN order_items oi ON o.id = oi.order_id
                INNER JOIN products p ON oi.product_id = p.id
                INNER JOIN categories c ON p.category_id = c.id
                WHERE o.status = 'completed'
                    AND DATE(o.created_at) BETWEEN '{start_date}' AND '{end_date}'
                    AND oi.quantity > 0
                GROUP BY p.id, p.name, c.name
                HAVING total_sold > 0
                ORDER BY total_sold DESC
                LIMIT 50
            """

            logger.info(f"Executing query...")
            df = DatabaseConnection.fetch_df(query)
            logger.info(f"Query completed in {time.time() - query_time:.2f}s - Rows: {len(df)}")
            
            # ===== HANDLE NO DATA =====
            if df.empty:
                # Get debug info
                date_info = FavoriteMenuAnalyzer.get_available_date_range()
                
                logger.warning("="*60)
                logger.warning("NO DATA FOUND IN REQUESTED RANGE")
                logger.warning(f"  Requested: {start_date} to {end_date}")
                if date_info:
                    logger.warning(f"  Available: {date_info['min_date']} to {date_info['max_date']}")
                logger.warning("="*60)
                
                return {
                    "success": False,
                    "message": f"Tidak ada data transaksi dalam periode {start_date} sampai {end_date}",
                    "available_data": date_info,
                    "suggestion": f"Gunakan range tanggal antara {date_info['min_date']} dan {date_info['max_date']}" if date_info else "Tidak ada data available",
                    "data": []
                }
            
            # ===== PROCESS DATA =====
            process_time = time.time()
            
            df['total_sold'] = pd.to_numeric(df['total_sold'], errors='coerce').fillna(0).astype(int)
            df['revenue'] = pd.to_numeric(df['revenue'], errors='coerce').fillna(0).astype(float)
            df['order_count'] = pd.to_numeric(df['order_count'], errors='coerce').fillna(0).astype(int)
            
            total_penjualan = df['total_sold'].sum()
            df['percentage'] = (df['total_sold'] / total_penjualan * 100).round(2) if total_penjualan > 0 else 0.0
            
            df_reset = df.reset_index(drop=True)
            
            result = []
            for idx, row in df_reset.iterrows():
                try:
                    order_count = int(row['order_count'])
                    total_sold = int(row['total_sold'])
                    
                    result.append({
                        "rank": idx + 1,
                        "id": int(row['id']),
                        "name": str(row['name']),
                        "category": str(row['category']),
                        "total_sold": total_sold,
                        "order_count": order_count,
                        "revenue": float(row['revenue']),
                        "percentage": float(row['percentage']),
                        "avg_per_order": round(total_sold / order_count, 2) if order_count > 0 else 0.0
                    })
                except (ValueError, TypeError) as e:
                    logger.warning(f"Skipping invalid row at index {idx}: {e}")
                    continue
            
            logger.info(f"Data processing completed in {time.time() - process_time:.2f}s")
            
            total_time = time.time() - start_time
            logger.info(f"Total analysis time: {total_time:.2f}s")
            
            return {
                "success": True,
                "message": "Analisis menu favorit berhasil",
                "period": {
                    "start": start_date,
                    "end": end_date,
                    "days": (end - start).days + 1
                },
                "summary": {
                    "total_menu_sold": int(df['total_sold'].sum()),
                    "total_revenue": float(df['revenue'].sum()),
                    "avg_items_per_menu": round(float(df['total_sold'].mean()), 2),
                    "unique_products": len(df),
                    "total_orders": int(df['order_count'].sum())
                },
                "data": result,
                "execution_time_seconds": round(total_time, 2)
            }
            
        except Exception as e:
            logger.error(f"Error in FavoriteMenuAnalyzer: {str(e)}", exc_info=True)
            return {
                "success": False,
                "message": f"Error: {str(e)}",
                "data": [],
                "error_detail": str(e)
            }