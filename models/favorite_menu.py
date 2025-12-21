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
    def _generate_stock_recommendations(df, period_days):
        """
        Generate rekomendasi stok berdasarkan pola penjualan
        """
        recommendations = []
        
        # Hitung rata-rata penjualan per hari
        df['avg_daily_sales'] = df['total_sold'] / period_days
        
        for _, row in df.head(20).iterrows():  # Top 20 products
            avg_daily = row['avg_daily_sales']
            
            # Klasifikasi produk
            if row['rank'] <= 5:
                priority = "CRITICAL"
                stock_days = 7  # Stock untuk 7 hari
                reason = "Menu paling laris, hindari kehabisan stok"
            elif row['rank'] <= 10:
                priority = "HIGH"
                stock_days = 5
                reason = "Menu favorit, maintain stok tinggi"
            elif row['rank'] <= 15:
                priority = "MEDIUM"
                stock_days = 4
                reason = "Menu populer, stok moderat"
            else:
                priority = "NORMAL"
                stock_days = 3
                reason = "Menu reguler, stok standard"
            
            # Hitung rekomendasi stok
            recommended_stock = int(avg_daily * stock_days * 1.2)  # +20% buffer
            min_stock = int(avg_daily * 2)  # Safety stock 2 hari
            
            recommendations.append({
                "product_id": int(row['id']),
                "product_name": row['name'],
                "category": row['category'],
                "priority": priority,
                "avg_daily_sales": round(avg_daily, 2),
                "recommended_stock": recommended_stock,
                "min_stock_level": min_stock,
                "stock_for_days": stock_days,
                "reason": reason
            })
        
        return recommendations
    
    @staticmethod
    def _generate_promotion_recommendations(df, total_revenue):
        """
        Generate rekomendasi promosi berdasarkan performa produk
        """
        promotions = []
        
        # 1. Bundle High Performers (Top 5)
        top_5 = df.head(5)
        if len(top_5) >= 2:
            promotions.append({
                "type": "BUNDLE",
                "strategy": "Paket Combo Favorit",
                "products": top_5['name'].tolist()[:3],
                "target": "Increase average order value",
                "description": f"Buat paket combo dari 3 menu terlaris dengan diskon 15-20%",
                "expected_impact": "Meningkatkan revenue per transaksi 25-35%",
                "priority": "HIGH"
            })
        
        # 2. Flash Sale untuk Top Seller
        top_product = df.iloc[0]
        promotions.append({
            "type": "FLASH_SALE",
            "strategy": "Flash Sale Best Seller",
            "products": [top_product['name']],
            "target": "Drive traffic & volume",
            "description": f"Flash sale {top_product['name']} di jam sepi (diskon 20% pukul 14:00-16:00)",
            "expected_impact": "Meningkatkan kunjungan di jam sepi 40-50%",
            "priority": "HIGH"
        })
        
        # 3. Cross-sell untuk produk rank 6-15
        mid_performers = df[df['rank'].between(6, 15)]
        if not mid_performers.empty:
            sample_products = mid_performers['name'].head(3).tolist()
            promotions.append({
                "type": "CROSS_SELL",
                "strategy": "Add-on Promotion",
                "products": sample_products,
                "target": "Boost mid-performers",
                "description": f"Tawarkan add-on dengan diskon 10% saat beli menu top 5",
                "expected_impact": "Meningkatkan penjualan mid-tier products 30%",
                "priority": "MEDIUM"
            })
        
        # 4. Loyalty Program untuk repeat orders
        high_repeat = df[df['order_count'] >= df['order_count'].quantile(0.75)]
        if not high_repeat.empty:
            promotions.append({
                "type": "LOYALTY",
                "strategy": "Repeat Customer Reward",
                "products": high_repeat['name'].head(5).tolist(),
                "target": "Increase customer retention",
                "description": "Beli 5x gratis 1 untuk menu dengan repeat order tinggi",
                "expected_impact": "Meningkatkan customer retention 20-25%",
                "priority": "MEDIUM"
            })
        
        # 5. Category Promotion
        category_sales = df.groupby('category').agg({
            'revenue': 'sum',
            'total_sold': 'sum'
        }).reset_index()
        category_sales['revenue_pct'] = round(category_sales['revenue'] / total_revenue * 100, 2)
        
        top_category = category_sales.iloc[0]
        promotions.append({
            "type": "CATEGORY_PROMO",
            "strategy": f"Hari {top_category['category']}",
            "products": df[df['category'] == top_category['category']]['name'].head(5).tolist(),
            "target": "Category awareness",
            "description": f"Diskon 15% semua menu {top_category['category']} setiap hari tertentu",
            "expected_impact": f"Leverage kategori terkuat ({top_category['revenue_pct']}% revenue)",
            "priority": "MEDIUM"
        })
        
        return promotions
    
    @staticmethod
    def _generate_insights(df, period_days):
        """
        Generate business insights dari data
        """
        insights = []
        
        # 1. Concentration Analysis (Pareto)
        df_sorted = df.sort_values('revenue', ascending=False).copy()
        df_sorted['revenue_cumsum'] = df_sorted['revenue'].cumsum()
        total_rev = df_sorted['revenue'].sum()
        df_sorted['revenue_cumsum_pct'] = round(df_sorted['revenue_cumsum'] / total_rev * 100, 2) if total_rev > 0 else 0
        
        top_80_count = len(df_sorted[df_sorted['revenue_cumsum_pct'] <= 80])
        top_80_pct = round(top_80_count / len(df_sorted) * 100, 1) if len(df_sorted) > 0 else 0
        
        insights.append({
            "category": "REVENUE_CONCENTRATION",
            "finding": f"{top_80_count} produk ({top_80_pct}%) menghasilkan 80% revenue",
            "recommendation": "Fokuskan inventory dan promosi pada produk-produk ini",
            "impact": "HIGH"
        })
        
        # 2. High Volume vs High Value
        high_volume = df[df['total_sold'] >= df['total_sold'].quantile(0.75)]
        high_value = df[df['revenue'] >= df['revenue'].quantile(0.75)]
        
        both = pd.merge(high_volume[['id', 'name']], high_value[['id', 'name']], on=['id', 'name'])
        
        insights.append({
            "category": "STAR_PRODUCTS",
            "finding": f"{len(both)} produk adalah 'star products' (volume tinggi & revenue tinggi)",
            "products": both['name'].tolist(),
            "recommendation": "Prioritas utama untuk never out of stock",
            "impact": "CRITICAL"
        })
        
        # 3. Average per order analysis
        df['avg_per_order_calc'] = df['total_sold'] / df['order_count']
        high_qty_per_order = df[df['avg_per_order_calc'] >= 2.0]
        
        if not high_qty_per_order.empty:
            insights.append({
                "category": "BULK_PURCHASE",
                "finding": f"{len(high_qty_per_order)} produk sering dibeli >1 qty per order",
                "products": high_qty_per_order['name'].head(5).tolist(),
                "recommendation": "Tawarkan multi-buy deals (beli 2 lebih murah)",
                "impact": "MEDIUM"
            })
        
        # 4. Sales velocity
        df['sales_velocity'] = df['total_sold'] / period_days
        fast_movers = df[df['sales_velocity'] >= df['sales_velocity'].quantile(0.8)]
        
        insights.append({
            "category": "FAST_MOVERS",
            "finding": f"{len(fast_movers)} produk dengan sales velocity tinggi",
            "recommendation": "Siapkan prep station khusus untuk fast movers ini",
            "impact": "HIGH"
        })
        
        return insights
    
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
                
                period_days = (end - start).days + 1
                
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
            total_revenue = df['revenue'].sum()
            df['percentage'] = (df['total_sold'] / total_penjualan * 100).round(2) if total_penjualan > 0 else 0.0
            
            df_reset = df.reset_index(drop=True)
            df_reset['rank'] = df_reset.index + 1
            
            # Build product list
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
            
            # ===== GENERATE RECOMMENDATIONS =====
            logger.info("Generating recommendations...")
            
            stock_recommendations = FavoriteMenuAnalyzer._generate_stock_recommendations(df_reset, period_days)
            promotion_recommendations = FavoriteMenuAnalyzer._generate_promotion_recommendations(df_reset, total_revenue)
            business_insights = FavoriteMenuAnalyzer._generate_insights(df_reset, period_days)
            
            logger.info(f"Data processing completed in {time.time() - process_time:.2f}s")
            
            total_time = time.time() - start_time
            logger.info(f"Total analysis time: {total_time:.2f}s")
            
            return {
                "success": True,
                "message": "Analisis menu favorit berhasil",
                "period": {
                    "start": start_date,
                    "end": end_date,
                    "days": period_days
                },
                "summary": {
                    "total_menu_sold": int(df['total_sold'].sum()),
                    "total_revenue": float(df['revenue'].sum()),
                    "avg_items_per_menu": round(float(df['total_sold'].mean()), 2),
                    "unique_products": len(df),
                    "total_orders": int(df['order_count'].sum())
                },
                "data": result,
                "recommendations": {
                    "stock_management": stock_recommendations,
                    "promotions": promotion_recommendations,
                    "insights": business_insights
                },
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