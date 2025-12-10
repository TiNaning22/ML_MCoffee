"""
Script untuk debug database connection dan query
Jalankan: python debug_database.py
"""

import pymysql
from datetime import datetime

# ===== KONFIGURASI DATABASE =====
DB_CONFIG = {
    'host': 'localhost',
    'port': 3306,
    'user': 'root',
    'password': '',  # Sesuaikan dengan password MySQL Anda
    'database': 'm-coffee',  # Pastikan nama database benar (ada tanda strip?)
    'charset': 'utf8mb4'
}

def test_connection():
    """Test 1: Cek koneksi database"""
    print("\n" + "="*60)
    print("TEST 1: Database Connection")
    print("="*60)
    
    try:
        conn = pymysql.connect(**DB_CONFIG)
        print("✅ Connection successful!")
        print(f"   Host: {DB_CONFIG['host']}")
        print(f"   Database: {DB_CONFIG['database']}")
        conn.close()
        return True
    except pymysql.Error as e:
        print(f"❌ Connection failed: {e}")
        return False

def test_tables():
    """Test 2: Cek apakah tabel ada"""
    print("\n" + "="*60)
    print("TEST 2: Check Tables")
    print("="*60)
    
    try:
        conn = pymysql.connect(**DB_CONFIG)
        cursor = conn.cursor()
        
        tables = ['orders', 'order_items', 'products', 'categories']
        for table in tables:
            cursor.execute(f"SELECT COUNT(*) as count FROM {table}")
            result = cursor.fetchone()
            print(f"✅ Table '{table}': {result[0]} rows")
        
        cursor.close()
        conn.close()
        return True
        
    except pymysql.Error as e:
        print(f"❌ Table check failed: {e}")
        return False

def test_orders_data():
    """Test 3: Cek data orders"""
    print("\n" + "="*60)
    print("TEST 3: Check Orders Data")
    print("="*60)
    
    try:
        conn = pymysql.connect(**DB_CONFIG)
        cursor = conn.cursor(pymysql.cursors.DictCursor)
        
        # Cek total orders
        cursor.execute("SELECT COUNT(*) as total FROM orders")
        total = cursor.fetchone()
        print(f"Total orders: {total['total']}")
        
        # Cek orders by status
        cursor.execute("""
            SELECT status, COUNT(*) as count 
            FROM orders 
            GROUP BY status
        """)
        statuses = cursor.fetchall()
        print("\nOrders by status:")
        for row in statuses:
            print(f"  {row['status']}: {row['count']}")
        
        # Cek date range
        cursor.execute("""
            SELECT 
                MIN(DATE(created_at)) as min_date,
                MAX(DATE(created_at)) as max_date
            FROM orders
        """)
        dates = cursor.fetchone()
        print(f"\nDate range:")
        print(f"  Min: {dates['min_date']}")
        print(f"  Max: {dates['max_date']}")
        
        # Cek sample orders
        cursor.execute("""
            SELECT id, status, DATE(created_at) as order_date
            FROM orders
            ORDER BY created_at DESC
            LIMIT 5
        """)
        orders = cursor.fetchall()
        print(f"\nSample orders (latest 5):")
        for order in orders:
            print(f"  ID: {order['id']}, Status: {order['status']}, Date: {order['order_date']}")
        
        cursor.close()
        conn.close()
        return True
        
    except pymysql.Error as e:
        print(f"❌ Orders data check failed: {e}")
        return False

def test_query():
    """Test 4: Test exact query dari API"""
    print("\n" + "="*60)
    print("TEST 4: Test Actual Query")
    print("="*60)
    
    try:
        conn = pymysql.connect(**DB_CONFIG)
        cursor = conn.cursor(pymysql.cursors.DictCursor)
        
        # Query yang sama dengan di API
        query = """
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
                AND DATE(o.created_at) BETWEEN '2025-01-01' AND '2025-12-31'
            GROUP BY p.id, p.name, c.name
            ORDER BY total_sold DESC
            LIMIT 10
        """
        
        print("Executing query...")
        cursor.execute(query)
        results = cursor.fetchall()
        
        print(f"\n✅ Query returned {len(results)} rows")
        
        if results:
            print("\nTop 5 results:")
            for idx, row in enumerate(results[:5], 1):
                print(f"{idx}. {row['name']} ({row['category']}): {row['total_sold']} sold")
        else:
            print("\n⚠️  Query returned 0 rows!")
            print("\nTroubleshooting:")
            print("1. Check if status column has 'completed' value (case-sensitive)")
            print("2. Check date format in created_at column")
            print("3. Check if there are order_items linked to orders")
            
            # Additional checks
            cursor.execute("""
                SELECT COUNT(*) as count 
                FROM orders 
                WHERE status = 'completed'
            """)
            completed = cursor.fetchone()
            print(f"\n   Orders with status='completed': {completed['count']}")
            
            cursor.execute("""
                SELECT COUNT(*) as count 
                FROM orders 
                WHERE DATE(created_at) BETWEEN '2025-01-01' AND '2025-12-31'
            """)
            in_range = cursor.fetchone()
            print(f"   Orders in date range: {in_range['count']}")
            
            cursor.execute("""
                SELECT COUNT(*) as count 
                FROM orders o
                JOIN order_items oi ON o.id = oi.order_id
                WHERE o.status = 'completed' 
                    AND DATE(o.created_at) BETWEEN '2025-01-01' AND '2025-12-31'
            """)
            with_items = cursor.fetchone()
            print(f"   Completed orders with items in range: {with_items['count']}")
        
        cursor.close()
        conn.close()
        return len(results) > 0
        
    except pymysql.Error as e:
        print(f"❌ Query test failed: {e}")
        return False

def check_status_values():
    """Test 5: Cek nilai status yang sebenarnya"""
    print("\n" + "="*60)
    print("TEST 5: Check Actual Status Values")
    print("="*60)
    
    try:
        conn = pymysql.connect(**DB_CONFIG)
        cursor = conn.cursor(pymysql.cursors.DictCursor)
        
        cursor.execute("""
            SELECT DISTINCT status 
            FROM orders 
            ORDER BY status
        """)
        statuses = cursor.fetchall()
        
        print("Status values in database:")
        for row in statuses:
            print(f"  '{row['status']}'")
        
        print("\n⚠️  Note: Status is case-sensitive!")
        print("   If you see 'Completed' instead of 'completed', update your query")
        
        cursor.close()
        conn.close()
        return True
        
    except pymysql.Error as e:
        print(f"❌ Status check failed: {e}")
        return False

def main():
    """Run all tests"""
    print("\n" + "="*60)
    print("M-COFFEE DATABASE DIAGNOSTIC")
    print("="*60)
    
    results = {
        "Connection": test_connection(),
        "Tables": test_tables(),
        "Orders Data": test_orders_data(),
        "Status Values": check_status_values(),
        "Query Test": test_query()
    }
    
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    for test, passed in results.items():
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"{test}: {status}")
    
    if not all(results.values()):
        print("\n⚠️  Some tests failed. Please check the details above.")
    else:
        print("\n✅ All tests passed!")

if __name__ == "__main__":
    main()