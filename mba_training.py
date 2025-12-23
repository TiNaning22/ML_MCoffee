"""
Script untuk melatih dan mengevaluasi Market Basket Analysis Model
Gunakan script ini untuk:
1. Melatih model dengan data historis
2. Evaluasi performa model
3. Tuning hyperparameter
4. Visualisasi hasil
"""

import pandas as pd
import numpy as np
from mlxtend.frequent_patterns import apriori, association_rules
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
from db.connection import DatabaseConnection
from config import Config

class MBAModelTrainer:
    
    def __init__(self):
        self.metrics = {
            'support_values': [],
            'confidence_values': [],
            'lift_values': [],
            'rule_counts': []
        }
    
    def train_and_evaluate(self, days_back=90, min_support_range=[0.01, 0.02, 0.03, 0.05]):
        """
        Melatih model dengan berbagai parameter dan evaluasi hasilnya
        
        Args:
            days_back: Berapa hari ke belakang untuk data training
            min_support_range: List nilai min_support untuk dicoba
        """
        print("=" * 70)
        print("MARKET BASKET ANALYSIS - MODEL TRAINING")
        print("=" * 70)
        
        # 1. Load Data Training
        print(f"\n[1/5] Loading data {days_back} hari terakhir...")
        df = self._load_training_data(days_back)
        
        if df.empty:
            print("❌ Tidak ada data untuk training!")
            return None
        
        print(f"✓ Data loaded: {len(df)} transaksi item")
        print(f"  - Total transaksi unik: {df['order_number'].nunique()}")
        print(f"  - Total produk unik: {df['product_name'].nunique()}")
        
        # 2. Preprocessing & Create Basket
        print("\n[2/5] Preprocessing data dan membuat basket...")
        basket = self._create_basket(df)
        print(f"✓ Basket created: {basket.shape[0]} transaksi × {basket.shape[1]} produk")
        
        # 3. Training dengan berbagai parameter
        print(f"\n[3/5] Training model dengan {len(min_support_range)} variasi min_support...")
        best_config = self._train_multiple_configs(basket, min_support_range)
        
        # 4. Evaluasi model terbaik
        print("\n[4/5] Evaluasi model terbaik...")
        evaluation = self._evaluate_model(basket, best_config)
        
        # 5. Generate insights
        print("\n[5/5] Generate business insights...")
        insights = self._generate_training_insights(df, evaluation)
        
        # Print Summary
        self._print_training_summary(best_config, evaluation, insights)
        
        # Save results
        self._save_training_results(best_config, evaluation, insights)
        
        return {
            'best_config': best_config,
            'evaluation': evaluation,
            'insights': insights
        }
    
    def _load_training_data(self, days_back):
        """Load data untuk training"""
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days_back)
        
        query = f"""
            SELECT 
                o.order_number,
                o.created_at,
                p.id as product_id,
                p.name as product_name,
                c.name as category_name,
                oi.quantity,
                oi.price
            FROM orders o
            JOIN order_items oi ON o.id = oi.order_id
            JOIN products p ON oi.product_id = p.id
            LEFT JOIN categories c ON p.category_id = c.id
            WHERE o.status = 'completed' 
                AND o.created_at >= '{start_date.strftime('%Y-%m-%d')}'
                AND o.created_at <= '{end_date.strftime('%Y-%m-%d')}'
            ORDER BY o.order_number
        """
        
        return DatabaseConnection.fetch_df(query)
    
    def _create_basket(self, df):
        """Buat basket matrix dari dataframe"""
        # Hapus duplikat (1 produk per transaksi dihitung 1x saja)
        df_unique = df.drop_duplicates(subset=['order_number', 'product_name'])
        
        # Buat crosstab
        basket = pd.crosstab(df_unique['order_number'], df_unique['product_name'])
        
        # Konversi ke binary (0/1)
        basket = basket.astype(bool).astype(int)
        
        return basket
    
    def _train_multiple_configs(self, basket, min_support_range):
        """Training dengan berbagai konfigurasi parameter"""
        results = []
        
        for min_sup in min_support_range:
            print(f"\n  Testing min_support = {min_sup}...")
            
            try:
                # Apply Apriori
                frequent_itemsets = apriori(
                    basket,
                    min_support=min_sup,
                    use_colnames=True
                )
                
                if len(frequent_itemsets) == 0:
                    print(f"    ⚠️  Tidak ada frequent itemsets dengan support {min_sup}")
                    continue
                
                # Generate rules
                rules = association_rules(
                    frequent_itemsets,
                    metric="confidence",
                    min_threshold=0.3
                )
                
                # Hitung metrics
                avg_confidence = rules['confidence'].mean() if len(rules) > 0 else 0
                avg_lift = rules['lift'].mean() if len(rules) > 0 else 0
                strong_rules = len(rules[rules['lift'] > 1.5]) if len(rules) > 0 else 0
                
                results.append({
                    'min_support': min_sup,
                    'itemsets_count': len(frequent_itemsets),
                    'rules_count': len(rules),
                    'strong_rules': strong_rules,
                    'avg_confidence': avg_confidence,
                    'avg_lift': avg_lift,
                    'score': strong_rules * avg_lift  # Custom scoring
                })
                
                print(f"    ✓ Itemsets: {len(frequent_itemsets)}, Rules: {len(rules)}, Strong: {strong_rules}")
                
            except Exception as e:
                print(f"    ❌ Error: {str(e)}")
        
        if not results:
            return {'min_support': 0.01, 'score': 0}
        
        # Pilih konfigurasi terbaik
        best = max(results, key=lambda x: x['score'])
        print(f"\n  ✓ Best configuration: min_support = {best['min_support']}")
        
        return best
    
    def _evaluate_model(self, basket, config):
        """Evaluasi performa model"""
        min_sup = config['min_support']
        
        # Apply Apriori dengan config terbaik
        frequent_itemsets = apriori(
            basket,
            min_support=min_sup,
            use_colnames=True
        )
        
        # Generate rules
        rules = association_rules(
            frequent_itemsets,
            metric="confidence",
            min_threshold=0.3
        )
        
        if len(rules) == 0:
            return {
                'total_rules': 0,
                'quality_metrics': {},
                'top_rules': []
            }
        
        # Analisis kualitas rules
        quality_metrics = {
            'total_rules': len(rules),
            'high_confidence': len(rules[rules['confidence'] > 0.7]),
            'high_lift': len(rules[rules['lift'] > 2.0]),
            'actionable_rules': len(rules[(rules['confidence'] > 0.5) & (rules['lift'] > 1.5)]),
            'avg_confidence': round(rules['confidence'].mean(), 3),
            'avg_lift': round(rules['lift'].mean(), 3),
            'max_lift': round(rules['lift'].max(), 3)
        }
        
        # Top rules
        top_rules = []
        rules_sorted = rules.sort_values(['lift', 'confidence'], ascending=False)
        
        for idx, row in rules_sorted.head(10).iterrows():
            top_rules.append({
                'antecedents': list(row['antecedents']),
                'consequents': list(row['consequents']),
                'support': round(row['support'], 4),
                'confidence': round(row['confidence'], 3),
                'lift': round(row['lift'], 3)
            })
        
        return {
            'total_rules': len(rules),
            'quality_metrics': quality_metrics,
            'top_rules': top_rules,
            'rules_df': rules
        }
    
    def _generate_training_insights(self, df, evaluation):
        """Generate insights dari hasil training"""
        insights = []
        
        # Data quality
        total_tx = df['order_number'].nunique()
        avg_items = len(df) / total_tx
        insights.append(f"Dataset: {total_tx} transaksi, rata-rata {avg_items:.1f} item/transaksi")
        
        # Model quality
        metrics = evaluation.get('quality_metrics', {})
        if metrics:
            insights.append(f"Model menghasilkan {metrics['total_rules']} rules")
            insights.append(f"{metrics['actionable_rules']} rules actionable untuk bisnis")
            insights.append(f"Rata-rata lift: {metrics['avg_lift']}, max lift: {metrics['max_lift']}")
        
        # Recommendations
        if metrics.get('actionable_rules', 0) > 20:
            insights.append("✓ Model siap untuk produksi (cukup banyak rules berkualitas)")
        elif metrics.get('actionable_rules', 0) > 10:
            insights.append("⚠️  Model cukup baik, pertimbangkan tambah data training")
        else:
            insights.append("❌ Model perlu lebih banyak data atau tuning parameter")
        
        return insights
    
    def _print_training_summary(self, config, evaluation, insights):
        """Print ringkasan hasil training"""
        print("\n" + "=" * 70)
        print("TRAINING SUMMARY")
        print("=" * 70)
        
        print(f"\n✓ Best Configuration:")
        print(f"  - Min Support: {config['min_support']}")
        print(f"  - Rules Generated: {config.get('rules_count', 0)}")
        print(f"  - Strong Rules: {config.get('strong_rules', 0)}")
        
        metrics = evaluation.get('quality_metrics', {})
        if metrics:
            print(f"\n✓ Model Quality:")
            print(f"  - Total Rules: {metrics['total_rules']}")
            print(f"  - High Confidence (>0.7): {metrics['high_confidence']}")
            print(f"  - High Lift (>2.0): {metrics['high_lift']}")
            print(f"  - Actionable Rules: {metrics['actionable_rules']}")
            print(f"  - Avg Confidence: {metrics['avg_confidence']:.1%}")
            print(f"  - Avg Lift: {metrics['avg_lift']:.2f}")
        
        print(f"\n✓ Insights:")
        for i, insight in enumerate(insights, 1):
            print(f"  {i}. {insight}")
        
        print(f"\n✓ Top 5 Rules:")
        for i, rule in enumerate(evaluation.get('top_rules', [])[:5], 1):
            ant = ', '.join(rule['antecedents'])
            cons = ', '.join(rule['consequents'])
            print(f"  {i}. {ant} → {cons}")
            print(f"     Confidence: {rule['confidence']:.1%}, Lift: {rule['lift']:.2f}")
        
        print("\n" + "=" * 70)
    
    def _save_training_results(self, config, evaluation, insights):
        """Simpan hasil training ke file"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"mba_training_results_{timestamp}.txt"
        
        with open(filename, 'w') as f:
            f.write("MARKET BASKET ANALYSIS - TRAINING RESULTS\n")
            f.write("=" * 70 + "\n\n")
            f.write(f"Timestamp: {datetime.now()}\n\n")
            
            f.write("Best Configuration:\n")
            f.write(f"  Min Support: {config['min_support']}\n")
            f.write(f"  Rules Count: {config.get('rules_count', 0)}\n\n")
            
            f.write("Quality Metrics:\n")
            for key, value in evaluation.get('quality_metrics', {}).items():
                f.write(f"  {key}: {value}\n")
            
            f.write("\nInsights:\n")
            for insight in insights:
                f.write(f"  - {insight}\n")
        
        print(f"\n✓ Results saved to: {filename}")
    
    def visualize_results(self, evaluation):
        """Visualisasi hasil training"""
        rules = evaluation.get('rules_df')
        
        if rules is None or len(rules) == 0:
            print("Tidak ada rules untuk divisualisasikan")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Support vs Confidence
        axes[0, 0].scatter(rules['support'], rules['confidence'], alpha=0.5)
        axes[0, 0].set_xlabel('Support')
        axes[0, 0].set_ylabel('Confidence')
        axes[0, 0].set_title('Support vs Confidence')
        
        # 2. Support vs Lift
        axes[0, 1].scatter(rules['support'], rules['lift'], alpha=0.5, color='green')
        axes[0, 1].set_xlabel('Support')
        axes[0, 1].set_ylabel('Lift')
        axes[0, 1].set_title('Support vs Lift')
        
        # 3. Confidence Distribution
        axes[1, 0].hist(rules['confidence'], bins=20, edgecolor='black')
        axes[1, 0].set_xlabel('Confidence')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].set_title('Confidence Distribution')
        
        # 4. Lift Distribution
        axes[1, 1].hist(rules['lift'], bins=20, edgecolor='black', color='orange')
        axes[1, 1].set_xlabel('Lift')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].set_title('Lift Distribution')
        
        plt.tight_layout()
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'mba_training_viz_{timestamp}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"\n✓ Visualization saved to: {filename}")
        plt.show()


# ============================================================================
# CARA PENGGUNAAN
# ============================================================================

if __name__ == "__main__":
    """
    Jalankan script ini untuk melatih model
    """
    
    print("""
    ╔════════════════════════════════════════════════════════════════╗
    ║        MARKET BASKET ANALYSIS - MODEL TRAINING SCRIPT          ║
    ╚════════════════════════════════════════════════════════════════╝
    """)
    
    # Inisialisasi trainer
    trainer = MBAModelTrainer()
    
    # Training dengan berbagai konfigurasi
    results = trainer.train_and_evaluate(
        days_back=90,  # Data 90 hari terakhir
        min_support_range=[0.01, 0.02, 0.03, 0.05, 0.07, 0.1]  # Coba berbagai threshold
    )
    
    # Visualisasi hasil (optional)
    if results and results['evaluation']['total_rules'] > 0:
        print("\nGenerating visualizations...")
        trainer.visualize_results(results['evaluation'])
    
    print("\n✓ Training selesai!")
    print("\nNext steps:")
    print("1. Review hasil training di file .txt yang di-generate")
    print("2. Adjust min_support di config.py berdasarkan best configuration")
    print("3. Test model dengan get_product_recommendations()")
    print("4. Deploy ke production jika hasil memuaskan")