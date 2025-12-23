import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Config:
    """Configuration class untuk M-Coffee ML Microservice"""
    
    # ==================== API Configuration ====================
    API_HOST = os.getenv("API_HOST", "0.0.0.0")
    API_PORT = int(os.getenv("API_PORT", 5000))
    
    # ==================== Database Configuration ====================
    # ✅ PERBAIKI: Hapus spasi di nama variable
    MYSQL_HOST = os.getenv("MYSQL_HOST", "localhost")
    MYSQL_PORT = int(os.getenv("MYSQL_PORT", 3306))
    MYSQL_USER = os.getenv("MYSQL_USER", "root")
    MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "")
    MYSQL_DB = os.getenv("MYSQL_DB", "m-coffee")
    
    # Database Pool Settings
    DB_POOL_SIZE = int(os.getenv("DB_POOL_SIZE", 10))
    DB_POOL_MIN_CACHED = int(os.getenv("DB_POOL_MIN_CACHED", 2))
    DB_POOL_MAX_CACHED = int(os.getenv("DB_POOL_MAX_CACHED", 5))
    
    # Database Timeout Settings
    DB_CONNECT_TIMEOUT = int(os.getenv("DB_CONNECT_TIMEOUT", 15))
    DB_READ_TIMEOUT = int(os.getenv("DB_READ_TIMEOUT", 60))
    DB_WRITE_TIMEOUT = int(os.getenv("DB_WRITE_TIMEOUT", 60))
    
    # ==================== ML Model Configuration ====================
    # Favorite Menu Settings
    MIN_SALES_THRESHOLD = int(os.getenv("MIN_SALES_THRESHOLD", 5))
    TOP_MENU_LIMIT = int(os.getenv("TOP_MENU_LIMIT", 10))
    FAVORITE_MENU_LIMIT = 10
    
    # Market Basket Analysis Settings
    MIN_SUPPORT = float(os.getenv("MIN_SUPPORT", 0.03))  # 1%
    MIN_CONFIDENCE = float(os.getenv("MIN_CONFIDENCE", 0.5))  # 30%
    MIN_LIFT = float(os.getenv("MIN_LIFT", 1.5))
    MIN_FREQUENCY = int(os.getenv("MIN_FREQUENCY", 5))
    MAX_BASKET_RULES = int(os.getenv("MAX_BASKET_RULES", 20))
    
    # Sales Forecast Settings
    FORECAST_MIN_DATA_POINTS = int(os.getenv("FORECAST_MIN_DATA_POINTS", 30))
    FORECAST_MAX_DAYS = int(os.getenv("FORECAST_MAX_DAYS", 365))
    ARIMA_ORDER = tuple(map(int, os.getenv("ARIMA_ORDER", "1,1,1").split(",")))
    
    # ==================== Query Limits ====================
    MAX_QUERY_ROWS = int(os.getenv("MAX_QUERY_ROWS", 100000))
    MAX_DATE_RANGE_DAYS = int(os.getenv("MAX_DATE_RANGE_DAYS", 365))
    
    # ==================== Logging Configuration ====================
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    LOG_FILE = os.getenv("LOG_FILE", "logs/app.log")
    LOG_MAX_BYTES = int(os.getenv("LOG_MAX_BYTES", 10485760))  # 10MB
    LOG_BACKUP_COUNT = int(os.getenv("LOG_BACKUP_COUNT", 5))
    
    # ==================== Performance Settings ====================
    REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", 60))
    ANALYZER_TIMEOUT = int(os.getenv("ANALYZER_TIMEOUT", 45))
    FORECAST_TIMEOUT = int(os.getenv("FORECAST_TIMEOUT", 90))
    
    @classmethod
    def validate(cls):
        """Validate configuration"""
        errors = []
        
        # Validate database config
        if not cls.MYSQL_HOST:
            errors.append("MYSQL_HOST is required")
        if not cls.MYSQL_USER:
            errors.append("MYSQL_USER is required")
        if not cls.MYSQL_DB:
            errors.append("MYSQL_DB is required")
        
        # Validate numeric ranges
        if cls.MIN_SUPPORT <= 0 or cls.MIN_SUPPORT >= 1:
            errors.append("MIN_SUPPORT must be between 0 and 1")
        if cls.MIN_CONFIDENCE <= 0 or cls.MIN_CONFIDENCE >= 1:
            errors.append("MIN_CONFIDENCE must be between 0 and 1")
        
        if errors:
            raise ValueError(f"Configuration errors: {', '.join(errors)}")
        
        return True
    
    @classmethod
    def display(cls):
        """Display current configuration (hide sensitive data)"""
        print("=" * 60)
        print("M-Coffee ML Microservice Configuration")
        print("=" * 60)
        print(f"API Host: {cls.API_HOST}:{cls.API_PORT}")
        print(f"Database: {cls.MYSQL_USER}@{cls.MYSQL_HOST}:{cls.MYSQL_PORT}/{cls.MYSQL_DB}")
        print(f"Connection Pool: min={cls.DB_POOL_MIN_CACHED}, max={cls.DB_POOL_SIZE}")
        print(f"Timeouts: connect={cls.DB_CONNECT_TIMEOUT}s, read={cls.DB_READ_TIMEOUT}s")
        print(f"Log Level: {cls.LOG_LEVEL}")
        print("=" * 60)

# Validate config saat module di-import
try:
    Config.validate()
except Exception as e:
    print(f"⚠️ Configuration Warning: {e}")