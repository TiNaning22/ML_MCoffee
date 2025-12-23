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
        
        PERBAIKAN:
        1. Min support lebih tinggi (2% bukan 1%)
        2. Min confidence lebih ketat (50% bukan 30%)
        3. Filter minimum transaksi
        4. Validasi kualitas rules
        """
        try:
            if not product_ids or len(product_ids) == 0:
                return {
                    "success": True,
                    "recommendations": [],
                    "message": "Belum ada produk di keranjang"
                }
            
            # ✅ Ambil nama produk yang ada di keranjang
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
            
            # ✅ PERBAIKAN: Gunakan data 60 hari (lebih banyak data = pattern lebih reliable)
            query = """
                SELECT 
                    o.order_number,
                    p.id as product_id,
                    p.name as product_name
                FROM orders o
                JOIN order_items oi ON o.id = oi.order_id
                JOIN products p ON oi.product_id = p.id
                WHERE o.status = 'completed' 
                    AND o.created_at >= DATE_SUB(NOW(), INTERVAL 60 DAY)
                ORDER BY o.order_number
            """
            
            df = DatabaseConnection.fetch_df(query)
            
            if df.empty:
                return {
                    "success": True,
                    "recommendations": [],
                    "message": "Data transaksi tidak cukup untuk rekomendasi"
                }
            
            # ✅ Hitung total transaksi
            total_transactions = df['order_number'].nunique()
            
            # ✅ PERBAIKAN: Minimum 50 transaksi untuk analisis reliable
            if total_transactions < 50:
                return {
                    "success": True,
                    "recommendations": [],
                    "message": f"Data transaksi terlalu sedikit ({total_transactions} transaksi). Minimal 50 transaksi diperlukan."
                }
            
            # ✅ Buat basket
            df_unique = df.drop_duplicates(subset=['order_number', 'product_name'])
            basket = pd.crosstab(df_unique['order_number'], df_unique['product_name'])
            basket = basket.astype(bool).astype(int)
            
            # ✅ Cek apakah produk yang dicari ada di basket
            missing_products = [p for p in product_names if p not in basket.columns]
            if missing_products:
                return {
                    "success": True,
                    "recommendations": [],
                    "message": f"Produk {', '.join(missing_products)} belum memiliki histori pembelian yang cukup"
                }
            
            # ✅ PERBAIKAN: Min support lebih tinggi
            # Support 0.02 = minimal 2% dari total transaksi
            # Contoh: Jika ada 100 transaksi, kombinasi harus muncul minimal 2x
            min_support = max(0.02, 3 / total_transactions)  # Minimal 3 transaksi ATAU 2%
            
            frequent_itemsets = apriori(
                basket, 
                min_support=min_support,
                use_colnames=True,
                max_len=2  # Hanya pair (A -> B)
            )
            
            if len(frequent_itemsets) == 0:
                return {
                    "success": True,
                    "recommendations": [],
                    "message": "Tidak ada pola pembelian yang signifikan ditemukan"
                }
            
            # ✅ PERBAIKAN: Min confidence lebih ketat (50% bukan 30%)
            rules = association_rules(
                frequent_itemsets, 
                metric="confidence", 
                min_threshold=0.5  # 50% confidence
            )
            
            if len(rules) == 0:
                return {
                    "success": True,
                    "recommendations": [],
                    "message": "Tidak ada asosiasi yang kuat ditemukan (confidence < 50%)"
                }
            
            # ✅ PERBAIKAN: Filter rules dengan lift > 1.2 (asosiasi meaningful)
            rules = rules[rules['lift'] > 1.2]
            
            if len(rules) == 0:
                return {
                    "success": True,
                    "recommendations": [],
                    "message": "Tidak ada asosiasi yang bermakna (lift < 1.2)"
                }
            
            # ✅ Filter rules: antecedent harus salah satu produk di keranjang
            recommendations = []
            seen_products = set()
            
            # Sort by confidence DESC, then lift DESC
            rules_sorted = rules.sort_values(['confidence', 'lift'], ascending=False)
            
            for _, row in rules_sorted.iterrows():
                antecedents = list(row['antecedents'])
                consequents = list(row['consequents'])
                
                # Skip jika consequent > 1 item
                if len(consequents) != 1:
                    continue
                
                # ✅ PERBAIKAN: Cek apakah SEMUA antecedent ada di keranjang
                # Ini memastikan rekomendasi benar-benar berdasarkan produk yang ada
                if not all(ant in product_names for ant in antecedents):
                    continue
                
                recommended_product = consequents[0]
                
                # Skip jika produk sudah di keranjang atau sudah direkomendasi
                if recommended_product in product_names or recommended_product in seen_products:
                    continue
                
                # ✅ Hitung frekuensi aktual (jumlah transaksi yang contain rule ini)
                frequency = int(row['support'] * total_transactions)
                
                # ✅ PERBAIKAN: Minimal muncul 3x untuk dianggap valid
                if frequency < 3:
                    continue
                
                # Ambil product_id dari nama
                product_info = df[df['product_name'] == recommended_product].iloc[0]
                
                recommendations.append({
                    "product_id": int(product_info['product_id']),
                    "product_name": recommended_product,
                    "confidence": round(float(row['confidence']) * 100, 1),
                    "lift": round(float(row['lift']), 2),
                    "support": round(float(row['support']) * 100, 2),
                    "frequency": frequency,  # ✅ Tambahkan frequency
                    "reason": f"Dibeli {frequency}x bersamaan dengan {', '.join(antecedents)}"
                })
                
                seen_products.add(recommended_product)
                
                if len(recommendations) >= limit:
                    break
            
            return {
                "success": True,
                "recommendations": recommendations[:limit],
                "message": f"Ditemukan {len(recommendations)} rekomendasi produk (dari {total_transactions} transaksi)",
                "meta": {
                    "total_transactions": total_transactions,
                    "min_support_used": round(min_support * 100, 2),
                    "min_confidence": 50.0,
                    "min_lift": 1.2
                }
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
        PERBAIKAN: Threshold lebih ketat
        """
        try:
            # Auto-detect date range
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
            
            # ✅ PERBAIKAN: Minimum transaksi untuk analisis
            if total_transactions < 50:
                return {
                    "success": True,
                    "message": f"Data transaksi terlalu sedikit ({total_transactions}). Minimal 50 transaksi diperlukan.",
                    "data": {
                        "period": {"start": start_date, "end": end_date},
                        "statistics": {
                            "total_transactions": int(total_transactions),
                            "total_products_sold": int(total_products_sold),
                            "warning": "Data tidak cukup untuk analisis MBA"
                        },
                        "bundling_opportunities": [],
                        "top_combinations": []
                    }
                }
            
            # Buat basket
            df_unique = df.drop_duplicates(subset=['order_number', 'product_name'])
            basket = pd.crosstab(df_unique['order_number'], df_unique['product_name'])
            basket = basket.astype(bool).astype(int)
            
            # ✅ PERBAIKAN: Support adaptif
            min_support = max(0.03, 5 / total_transactions)  # 3% atau minimal 5 transaksi
            
            frequent_itemsets = apriori(
                basket, 
                min_support=min_support,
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
                        "top_combinations": []
                    }
                }
            
            # ✅ PERBAIKAN: Confidence minimal 40%, lift minimal 1.5
            rules = association_rules(
                frequent_itemsets, 
                metric="lift", 
                min_threshold=1.5
            )
            
            # Filter confidence
            rules = rules[rules['confidence'] >= 0.4]
            
            bundling_opportunities = []
            
            if len(rules) > 0:
                rules_sorted = rules.sort_values(['lift', 'confidence'], ascending=False)
                
                for idx, row in rules_sorted.head(15).iterrows():
                    antecedents = list(row['antecedents'])
                    consequents = list(row['consequents'])
                    
                    ant_names = ', '.join(antecedents)
                    cons_names = ', '.join(consequents)
                    
                    # Hitung harga
                    all_products = antecedents + consequents
                    prices = []
                    for prod in all_products:
                        price_df = df[df['product_name'] == prod]['price'].head(1)
                        if not price_df.empty:
                            prices.append(float(price_df.iloc[0]))
                    
                    bundle_price = sum(prices)
                    frequency = int(row['support'] * total_transactions)
                    
                    # ✅ Skip jika frequency < 5
                    if frequency < 5:
                        continue
                    
                    bundling_opportunities.append({
                        "products": antecedents + consequents,
                        "product_1": ant_names,
                        "product_2": cons_names,
                        "frequency": frequency,
                        "confidence": round(float(row['confidence']) * 100, 1),
                        "lift": round(float(row['lift']), 2),
                        "bundle_price": round(bundle_price, 2),
                        "potential_monthly_revenue": round(frequency * bundle_price * 0.9, 2),
                        "recommendation": PurchasePatternAnalyzer._get_bundling_recommendation(row)
                    })
            
            # Top combinations
            top_combinations = []
            frequent_sorted = frequent_itemsets.sort_values('support', ascending=False)
            for idx, row in frequent_sorted.head(10).iterrows():
                if len(row['itemsets']) >= 2:
                    items = list(row['itemsets'])
                    frequency = int(row['support'] * total_transactions)
                    
                    # ✅ Skip jika frequency < 5
                    if frequency < 5:
                        continue
                    
                    top_combinations.append({
                        "products": items,
                        "frequency": frequency,
                        "support": round(float(row['support']) * 100, 2)
                    })
            
            return {
                "success": True,
                "message": "Analisis pola pembelian berhasil",
                "data": {
                    "period": {"start": start_date, "end": end_date},
                    "statistics": {
                        "total_transactions": int(total_transactions),
                        "total_products_sold": int(total_products_sold),
                        "unique_products": df['product_name'].nunique(),
                        "avg_items_per_transaction": round(total_products_sold / total_transactions, 2)
                    },
                    "bundling_opportunities": bundling_opportunities[:10],
                    "top_combinations": top_combinations[:10],
                    "peak_hours": PurchasePatternAnalyzer._get_peak_hours(start_date, end_date),
                    "insights": PurchasePatternAnalyzer._generate_insights(bundling_opportunities),
                    "meta": {
                        "min_support_used": round(min_support * 100, 2),
                        "min_confidence": 40.0,
                        "min_lift": 1.5,
                        "min_frequency": 5
                    }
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
        confidence = float(rule_row['confidence'])
        lift = float(rule_row['lift'])
        
        if confidence > 0.7 and lift > 2.5:
            return "SANGAT DIREKOMENDASIKAN - Bundling Priority"
        elif confidence > 0.6 and lift > 2.0:
            return "DIREKOMENDASIKAN - Strong Association"
        elif confidence > 0.5 and lift > 1.5:
            return "Pertimbangkan untuk Cross-Selling"
        else:
            return "Pola Moderat - Perlu Monitoring"
    
    @staticmethod
    def _generate_insights(bundling_opportunities):
        if not bundling_opportunities:
            return ["Tidak ada bundling opportunity yang ditemukan dengan threshold saat ini"]
        
        insights = []
        
        top = bundling_opportunities[0]
        insights.append(
            f"Kombinasi terbaik: {top['product_1']} + {top['product_2']} "
            f"(confidence {top['confidence']}%, lift {top['lift']})"
        )
        
        total_potential = sum(b['potential_monthly_revenue'] for b in bundling_opportunities[:5])
        insights.append(
            f"Potensi revenue dari 5 bundling teratas: Rp {total_potential:,.0f}/bulan"
        )
        
        high_lift = [b for b in bundling_opportunities if b['lift'] > 2.5]
        if high_lift:
            insights.append(
                f"{len(high_lift)} kombinasi memiliki lift > 2.5 (sangat kuat)"
            )
        
        high_conf = [b for b in bundling_opportunities if b['confidence'] > 70]
        if high_conf:
            insights.append(
                f"{len(high_conf)} kombinasi memiliki confidence > 70%"
            )
        
        return insights
    
    @staticmethod
    def _get_peak_hours(start_date: str, end_date: str):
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