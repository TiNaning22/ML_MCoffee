import pandas as pd
from db.connection import DatabaseConnection
from config import Config
from datetime import datetime
import time
import logging

logger = logging.getLogger(__name__)

class FavoriteMenuAnalyzer:
    @staticmethod
    def analyze(start_date: str, end_date: str):
        """
        Analisis menu favorit berdasarkan frekuensi pembelian dan revenue
        """
        start_time = time.time()
        logger.info(f"Starting favorite menu analysis: {start_date} to {end_date}")
        
        try:
            # ===== STEP 1: QUERY DATABASE =====
            query_time = time.time()
            
            # 🔴 FIX 1: Added LIMIT value (50 items)
            query = f"""
                SELECT 
                    p.id,
                    p.name,
                    c.name as category,
                    SUM(oi.quantity) as total_sold,
                    SUM(oi.subtotal) as revenue,
                    COUNT(DISTINCT o.id) as order_count
                FROM orders o
                JOIN order_items oi ON o.id = oi.order_id
                JOIN products p ON oi.product_id = p.id
                JOIN categories c ON p.category_id = c.id
                WHERE o.status = 'completed' 
                    AND DATE(o.created_at) BETWEEN '{start_date}' AND '{end_date}'
                GROUP BY p.id, p.name, c.name
                ORDER BY total_sold DESC
                LIMIT 50
            """

            logger.info(f"Executing query...")
            df = DatabaseConnection.fetch_df(query)
            logger.info(f"Query completed in {time.time() - query_time:.2f}s - Rows: {len(df)}")
            
            if df.empty:
                logger.warning("No data found for this period")
                return {
                    "success": False,
                    "message": "Tidak ada data transaksi dalam periode tersebut",
                    "data": []
                }
            
            # ===== STEP 2: CONVERT DATA TYPES =====
            # 🔴 FIX 2: Ensure proper data types and handle any non-numeric values
            df['total_sold'] = pd.to_numeric(df['total_sold'], errors='coerce').fillna(0).astype(int)
            df['revenue'] = pd.to_numeric(df['revenue'], errors='coerce').fillna(0).astype(float)
            df['order_count'] = pd.to_numeric(df['order_count'], errors='coerce').fillna(0).astype(int)
            
            logger.info(f"Data types: {df.dtypes.to_dict()}")
            
            # ===== STEP 3: DATA PROCESSING =====
            process_time = time.time()
            
            total_penjualan = df['total_sold'].sum()
            
            # Calculate percentage
            if total_penjualan == 0:
                df['percentage'] = 0.0
            else:
                df['percentage'] = (df['total_sold'] / total_penjualan * 100).round(2)
            
            # 🔴 FIX 3: Use reset_index() to ensure proper indexing
            df_reset = df.reset_index(drop=True)
            
            result = []
            for idx, row in df_reset.iterrows():
                # 🔴 FIX 4: Add validation to ensure we're processing data rows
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
                    "end": end_date
                },
                "summary": {
                    "total_menu_sold": int(df['total_sold'].sum()),
                    "total_revenue": float(df['revenue'].sum()),
                    "avg_items_per_menu": round(float(df['total_sold'].mean()), 2)
                },
                "data": result,
                "execution_time_seconds": round(total_time, 2)
            }
            
        except Exception as e:
            logger.error(f"Error: {str(e)}", exc_info=True)
            return {
                "success": False,
                "message": f"Error: {str(e)}",
                "data": []
            }