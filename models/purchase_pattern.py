import pandas as pd
import numpy as np
from mlxtend.frequent_patterns import apriori, association_rules
from db.connection import DatabaseConnection
from config import Config
from datetime import datetime

class PurchasePatternAnalyzer:
    
    @staticmethod
    def get_product_recommendations(product_ids: list, limit: int = 5):
        """
        UNTUK POS: Dapatkan rekomendasi produk real-time berdasarkan produk yang sudah di-scan
        
        Args:
            product_ids: List of product IDs yang sudah ada di keranjang
            limit: Jumlah maksimal rekomendasi (default: 5)
            
        Returns:
            {
                "success": True/False,
                "recommendations": [
                    {
                        "product_id": 123,
                        "product_name": "Cappuccino",
                        "confidence": 0.85,
                        "lift": 2.3,
                        "reason": "Sering dibeli bersamaan dengan Espresso"
                    }
                ]
            }
        """
        try:
            if not product_ids or len(product_ids) == 0:
                return {
                    "success": True,
                    "recommendations": [],
                    "message": "Belum ada produk di keranjang"
                }
            
            # Ambil nama produk yang ada di keranjang
            product_ids_str = ','.join(map(str, product_ids))
            query_products = f"""
                SELECT id, name 
                FROM products 
                WHERE id IN ({product_ids_str})
            """
            df_products = DatabaseConnection.fetch_df(query_products)
            product_names = df_products['name'].tolist()
            
            if len(product_names) == 0:
                return {
                    "success": False,
                    "recommendations": [],
                    "message": "Produk tidak ditemukan"
                }
            
            # Ambil data transaksi 30 hari terakhir untuk analisis cepat
            query = """
                SELECT 
                    o.order_number,
                    p.id as product_id,
                    p.name as product_name
                FROM orders o
                JOIN order_items oi ON o.id = oi.order_id
                JOIN products p ON oi.product_id = p.id
                WHERE o.status = 'completed' 
                    AND o.created_at >= DATE_SUB(NOW(), INTERVAL 30 DAY)
                ORDER BY o.order_number
            """
            
            df = DatabaseConnection.fetch_df(query)
            
            if df.empty:
                return {
                    "success": True,
                    "recommendations": [],
                    "message": "Data transaksi tidak cukup untuk rekomendasi"
                }
            
            # Buat basket
            df_unique = df.drop_duplicates(subset=['order_number', 'product_name'])
            basket = pd.crosstab(df_unique['order_number'], df_unique['product_name'])
            basket = basket.astype(bool).astype(int)
            
            # Cek apakah produk yang dicari ada di basket
            missing_products = [p for p in product_names if p not in basket.columns]
            if missing_products:
                return {
                    "success": True,
                    "recommendations": [],
                    "message": f"Produk {', '.join(missing_products)} belum memiliki data histori pembelian"
                }
            
            # Apply Apriori dengan min_support lebih rendah untuk real-time
            frequent_itemsets = apriori(
                basket, 
                min_support=0.01,  # Lebih rendah untuk mendapat lebih banyak kombinasi
                use_colnames=True,
                max_len=2  # Hanya ambil pair (A -> B)
            )
            
            if len(frequent_itemsets) == 0:
                return {
                    "success": True,
                    "recommendations": [],
                    "message": "Tidak ada pola pembelian yang ditemukan"
                }
            
            # Generate rules
            rules = association_rules(
                frequent_itemsets, 
                metric="confidence", 
                min_threshold=0.3
            )
            
            if len(rules) == 0:
                return {
                    "success": True,
                    "recommendations": [],
                    "message": "Tidak ada asosiasi yang kuat ditemukan"
                }
            
            # Filter rules: antecedent harus salah satu produk di keranjang
            recommendations = []
            seen_products = set()
            
            for _, row in rules.iterrows():
                # Konversi frozenset ke list
                antecedents = list(row['antecedents'])
                consequents = list(row['consequents'])
                
                # Skip jika consequent > 1 item (kita hanya mau rekomendasi 1 produk)
                if len(consequents) != 1:
                    continue
                
                # Cek apakah antecedent match dengan produk di keranjang
                if any(ant in product_names for ant in antecedents):
                    recommended_product = consequents[0]
                    
                    # Skip jika produk sudah di keranjang atau sudah direkomendasi
                    if recommended_product in product_names or recommended_product in seen_products:
                        continue
                    
                    # Ambil product_id dari nama
                    product_info = df[df['product_name'] == recommended_product].iloc[0]
                    
                    recommendations.append({
                        "product_id": int(product_info['product_id']),
                        "product_name": recommended_product,
                        "confidence": round(float(row['confidence']) * 100, 1),  # Dalam persen
                        "lift": round(float(row['lift']), 2),
                        "support": round(float(row['support']) * 100, 2),
                        "reason": f"Sering dibeli dengan {', '.join(antecedents)}"
                    })
                    
                    seen_products.add(recommended_product)
                    
                    if len(recommendations) >= limit:
                        break
            
            # Sort by confidence
            recommendations.sort(key=lambda x: x['confidence'], reverse=True)
            
            return {
                "success": True,
                "recommendations": recommendations[:limit],
                "message": f"Ditemukan {len(recommendations)} rekomendasi produk"
            }
            
        except Exception as e:
            return {
                "success": False,
                "recommendations": [],
                "message": f"Error: {str(e)}"
            }
    
    @staticmethod
    def analyze_bundling_summary(start_date: str = None, end_date: str = None):
        """
        UNTUK DASHBOARD: Summary MBA untuk manajer/owner
        
        Returns data yang lebih komprehensif untuk analisis bisnis
        """
        try:
            # Auto-detect date range jika tidak diberikan
            if not start_date or not end_date:
                date_query = """
                    SELECT 
                        DATE(MIN(created_at)) as min_date,
                        DATE(MAX(created_at)) as max_date
                    FROM orders 
                    WHERE status = 'completed'
                """
                df_dates = DatabaseConnection.fetch_df(date_query)
                if not df_dates.empty:
                    start_date = str(df_dates.iloc[0]['min_date'])
                    end_date = str(df_dates.iloc[0]['max_date'])
            
            # Query transaksi
            query = f"""
                SELECT 
                    o.order_number,
                    p.id as product_id,
                    p.name as product_name,
                    p.category_id,
                    c.name as category_name,
                    oi.quantity,
                    oi.price
                FROM orders o
                JOIN order_items oi ON o.id = oi.order_id
                JOIN products p ON oi.product_id = p.id
                LEFT JOIN categories c ON p.category_id = c.id
                WHERE o.status = 'completed' 
                    AND DATE(o.created_at) BETWEEN '{start_date}' AND '{end_date}'
                ORDER BY o.order_number
            """
            
            df = DatabaseConnection.fetch_df(query)
            
            if df.empty:
                return {
                    "success": False,
                    "message": "Tidak ada data transaksi dalam periode tersebut",
                    "data": None
                }
            
            # Statistik dasar
            total_transactions = df['order_number'].nunique()
            total_products_sold = df['quantity'].sum()
            
            # Buat basket
            df_unique = df.drop_duplicates(subset=['order_number', 'product_name'])
            basket = pd.crosstab(df_unique['order_number'], df_unique['product_name'])
            basket = basket.astype(bool).astype(int)
            
            # Apply Apriori
            frequent_itemsets = apriori(
                basket, 
                min_support=Config.MIN_SUPPORT, 
                use_colnames=True
            )
            
            if len(frequent_itemsets) == 0:
                return {
                    "success": True,
                    "message": "Tidak ada pola pembelian yang signifikan ditemukan",
                    "data": {
                        "period": {"start": start_date, "end": end_date},
                        "statistics": {
                            "total_transactions": int(total_transactions),
                            "total_products_sold": int(total_products_sold)
                        },
                        "bundling_opportunities": [],
                        "top_combinations": [],
                        "peak_hours": PurchasePatternAnalyzer._get_peak_hours(start_date, end_date)
                    }
                }
            
            # Generate rules
            rules = association_rules(
                frequent_itemsets, 
                metric="lift", 
                min_threshold=1.0
            )
            
            bundling_opportunities = []
            top_combinations = []
            
            if len(rules) > 0:
                rules_sorted = rules.sort_values(['lift', 'confidence'], ascending=False)
                
                # Bundling opportunities (untuk promo/paket)
                for idx, row in rules_sorted.head(15).iterrows():
                    antecedents = list(row['antecedents'])
                    consequents = list(row['consequents'])
                    
                    # Hitung potential revenue (estimasi)
                    ant_names = ', '.join(antecedents)
                    cons_names = ', '.join(consequents)
                    
                    # Ambil harga produk
                    all_products = antecedents + consequents
                    prices = []
                    for prod in all_products:
                        price_df = df[df['product_name'] == prod]['price'].head(1)
                        if not price_df.empty:
                            prices.append(float(price_df.iloc[0]))
                    
                    bundle_price = sum(prices)
                    frequency = int(row['support'] * len(basket))
                    
                    bundling_opportunities.append({
                        "products": antecedents + consequents,
                        "product_1": ant_names,
                        "product_2": cons_names,
                        "frequency": frequency,
                        "confidence": round(float(row['confidence']) * 100, 1),
                        "lift": round(float(row['lift']), 2),
                        "bundle_price": round(bundle_price, 2),
                        "potential_monthly_revenue": round(frequency * bundle_price * 0.9, 2),  # Asumsi diskon 10%
                        "recommendation": PurchasePatternAnalyzer._get_bundling_recommendation(row)
                    })
                
                # Top combinations (most frequent)
                frequent_sorted = frequent_itemsets.sort_values('support', ascending=False)
                for idx, row in frequent_sorted.head(10).iterrows():
                    if len(row['itemsets']) >= 2:
                        items = list(row['itemsets'])
                        top_combinations.append({
                            "products": items,
                            "frequency": int(row['support'] * len(basket)),
                            "support": round(float(row['support']) * 100, 2)
                        })
            
            return {
                "success": True,
                "message": "Analisis pola pembelian berhasil",
                "data": {
                    "period": {
                        "start": start_date,
                        "end": end_date
                    },
                    "statistics": {
                        "total_transactions": int(total_transactions),
                        "total_products_sold": int(total_products_sold),
                        "unique_products": df['product_name'].nunique(),
                        "avg_items_per_transaction": round(total_products_sold / total_transactions, 2)
                    },
                    "bundling_opportunities": bundling_opportunities[:10],
                    "top_combinations": top_combinations[:10],
                    "peak_hours": PurchasePatternAnalyzer._get_peak_hours(start_date, end_date),
                    "insights": PurchasePatternAnalyzer._generate_insights(bundling_opportunities)
                }
            }
            
        except Exception as e:
            return {
                "success": False,
                "message": f"Error: {str(e)}",
                "data": None
            }
    
    @staticmethod
    def _get_bundling_recommendation(rule_row):
        """Generate rekomendasi aksi bisnis"""
        confidence = float(rule_row['confidence'])
        lift = float(rule_row['lift'])
        
        if confidence > 0.7 and lift > 2.0:
            return "SANGAT DIREKOMENDASIKAN untuk bundling/paket promo"
        elif confidence > 0.5 and lift > 1.5:
            return "Cocok untuk cross-selling di POS"
        elif lift > 1.2:
            return "Pertimbangkan untuk penempatan produk berdekatan"
        else:
            return "Pola lemah, perlu observasi lebih lanjut"
    
    @staticmethod
    def _generate_insights(bundling_opportunities):
        """Generate business insights"""
        if not bundling_opportunities:
            return []
        
        insights = []
        
        # Top opportunity
        top = bundling_opportunities[0]
        insights.append(f"Kombinasi terbaik: {top['product_1']} + {top['product_2']} dengan confidence {top['confidence']}%")
        
        # Revenue potential
        total_potential = sum(b['potential_monthly_revenue'] for b in bundling_opportunities[:5])
        insights.append(f"Potensi revenue dari 5 bundling teratas: Rp {total_potential:,.0f}/bulan")
        
        # High lift products
        high_lift = [b for b in bundling_opportunities if b['lift'] > 2.0]
        if high_lift:
            insights.append(f"{len(high_lift)} kombinasi memiliki lift > 2.0 (sangat kuat)")
        
        return insights
    
    @staticmethod
    def _get_peak_hours(start_date: str, end_date: str):
        """Identifikasi jam-jam sibuk pembelian"""
        try: 
            query = f"""
                SELECT 
                    HOUR(o.created_at) as hour,
                    COUNT(DISTINCT o.id) as transaction_count
                FROM orders o
                WHERE o.status = 'completed' 
                    AND DATE(o.created_at) BETWEEN '{start_date}' AND '{end_date}'
                GROUP BY HOUR(o.created_at)
                ORDER BY transaction_count DESC
                LIMIT 5
            """
            
            df = DatabaseConnection.fetch_df(query)
            
            peak_hours = []
            for idx, row in df.iterrows():
                hour = int(row['hour'])
                peak_hours.append({
                    "time_range": f"{hour:02d}:00-{(hour+1)%24:02d}:00",
                    "transaction_count": int(row['transaction_count'])
                })
            
            return peak_hours
            
        except Exception as e: 
            return []