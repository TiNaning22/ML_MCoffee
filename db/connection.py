import pymysql
import pandas as pd
from config import Config
from contextlib import contextmanager
import time
import logging

logger = logging.getLogger(__name__)

class DatabaseConnection:
    _connection = None
    
    @staticmethod
    @contextmanager
    def get_connection(use_dict_cursor=True):
        """Context manager untuk koneksi MySQL dengan retry logic"""
        conn = None
        retries = 3
        
        for attempt in range(retries):
            try:
                logger.info(f"Attempting database connection (attempt {attempt + 1}/{retries})...")
                
                # Gunakan cursor biasa untuk pandas.read_sql
                cursor_class = pymysql.cursors.DictCursor if use_dict_cursor else pymysql.cursors.Cursor
                
                conn = pymysql.connect(
                    host=Config.MYSQL_HOST,
                    port=Config.MYSQL_PORT,
                    user=Config.MYSQL_USER,
                    password=Config.MYSQL_PASSWORD,
                    database=Config.MYSQL_DB,
                    charset='utf8mb4',
                    cursorclass=cursor_class,
                    connect_timeout=10,
                    read_timeout=30,
                    write_timeout=30
                )
                
                logger.info("Database connection established")
                yield conn
                return
                
            except pymysql.Error as e:
                logger.warning(f"Connection attempt {attempt + 1} failed: {e}")
                if attempt < retries - 1:
                    time.sleep(2 ** attempt)  # Exponential backoff
                else:
                    raise Exception(f"Database connection failed after {retries} attempts: {e}")
            finally:
                if conn:
                    conn.close()

    @staticmethod
    def fetch_df(query: str) -> pd.DataFrame:
        """Fetch query dan return sebagai DataFrame dengan timing"""
        start = time.time()
        logger.info(f"Query: {query[:100]}...")
        
        # PENTING: Gunakan Cursor biasa (bukan DictCursor) untuk pandas.read_sql
        with DatabaseConnection.get_connection(use_dict_cursor=False) as conn:
            try:
                df = pd.read_sql(query, conn)
                elapsed = time.time() - start
                logger.info(f"Query executed in {elapsed:.2f}s, rows: {len(df)}")
                return df
            except Exception as e:
                logger.error(f"Query error: {e}")
                raise Exception(f"Query execution error: {e}")

    @staticmethod
    def execute_query(query: str):
        """Execute query tanpa return (INSERT, UPDATE, DELETE)"""
        with DatabaseConnection.get_connection() as conn:
            cursor = conn.cursor()
            try:
                cursor.execute(query)
                conn.commit()
                logger.info(f"Query executed, rows affected: {cursor.rowcount}")
                return {"success": True, "rows_affected": cursor.rowcount}
            except Exception as e: 
                conn.rollback()
                logger.error(f"Query error: {e}")
                raise Exception(f"Query execution error: {e}")
            finally:
                cursor.close()