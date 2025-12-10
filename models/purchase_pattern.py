import pandas as pd
import numpy as np
from mlxtend.frequent_patterns import apriori, association_rules
from db.connection import DatabaseConnection
from config import Config
from datetime import datetime

class PurchasePatternAnalyzer:
    @staticmethod
    def analyze_bundling(start_date: str, end_date: str):
        """
        Analisis pola pembelian menggunakan Market Basket Analysis (Apriori)
        
        Args:
            start_date:  Format YYYY-MM-DD
            end_date: Format YYYY-MM-DD
        """
        try:
            # Query untuk mendapatkan transaksi detail
            query = f"""
                SELECT 
                    o.order_number,
                    p.id as product_id,
                    p.name as product_name
                FROM orders o
                JOIN order_items oi ON o.id = oi.order_id
                JOIN products p ON oi.product_id = p.id
                WHERE o.status = 'completed' 
                    AND DATE(o.created_at) BETWEEN '{start_date}' AND '{end_date}'
                ORDER BY o.order_number
            """
            
            df = DatabaseConnection.fetch_df(query)
            
            if df.empty:
                return {
                    "success": False,
                    "message": "Tidak ada data transaksi dalam periode tersebut",
                    "bundling_recommendations": []
                }
            
            # Buat transaction basket (one-hot encoding)
            # Pastikan setiap kombinasi order-product hanya muncul sekali
            df_unique = df.drop_duplicates(subset=['order_number', 'product_name'])
            basket = pd.crosstab(df_unique['order_number'], df_unique['product_name'])
            
            # Pastikan semua nilai adalah 0 atau 1
            basket = basket.astype(bool).astype(int)
            
            # Apply Apriori algorithm
            frequent_itemsets = apriori(
                basket, 
                min_support=Config.MIN_SUPPORT, 
                use_colnames=True
            )
            
            if len(frequent_itemsets) == 0:
                return {
                    "success": True,
                    "message": "Tidak ada pola pembelian yang signifikan ditemukan",
                    "bundling_recommendations": [],
                    "peak_hours": PurchasePatternAnalyzer._get_peak_hours(start_date, end_date)
                }
            
            # Generate association rules
            rules = association_rules(
                frequent_itemsets, 
                metric="lift", 
                min_threshold=1.0
            )
            
            result = []
            if len(rules) > 0:
                # Sort by lift dan confidence
                rules_sorted = rules.sort_values(['lift', 'confidence'], ascending=False)
                
                for idx, row in rules_sorted.iterrows():
                    antecedents = ', '.join(list(row['antecedents']))
                    consequents = ', '.join(list(row['consequents']))
                    
                    result.append({
                        "product_1": antecedents,
                        "product_2": consequents,
                        "frequency": int(row['support'] * len(basket)),
                        "support": float(row['support']),
                        "confidence": float(row['confidence']),
                        "lift": float(row['lift']),
                        "best_time": "peak hours"  # akan ditambah logic
                    })
            
            return {
                "success": True,
                "message": "Analisis pola pembelian berhasil",
                "period": {
                    "start": start_date,
                    "end": end_date
                },
                "bundling_recommendations": result[:10],  # Top 10
                "peak_hours": PurchasePatternAnalyzer._get_peak_hours(start_date, end_date)
            }
            
        except Exception as e:
            return {
                "success": False,
                "message": f"Error: {str(e)}",
                "bundling_recommendations": []
            }
    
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
            """
            
            df = DatabaseConnection.fetch_df(query)
            
            peak_hours = {}
            for idx, row in df.iterrows():
                peak_hours[f"{int(row['hour']):02d}:00-{(int(row['hour'])+1)%24:02d}:00"] = int(row['transaction_count'])
            
            return peak_hours
            
        except Exception as e: 
            return {}