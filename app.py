from fastapi import FastAPI, Query, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from datetime import datetime, timedelta
import asyncio
from models.favorite_menu import FavoriteMenuAnalyzer
from models.purchase_pattern import PurchasePatternAnalyzer
from models.sales_forecast import SalesForecastAnalyzer
from config import Config
from utils.logger import setup_logger
import logging

# ===== SETUP LOGGER (PENTING!) =====
setup_logger()
logger = logging.getLogger(__name__)

app = FastAPI(
    title="M-Coffee ML Microservice",
    description="API untuk analisis ML: Menu Favorit, Pola Pembelian, Prediksi Tren",
    version="1.0.0"
)

# ===== FIX 1: Tambahkan timeout middleware =====
@app.middleware("http")
async def timeout_middleware(request: Request, call_next):
    try:
        # Set timeout 60 detik untuk semua request
        return await asyncio.wait_for(call_next(request), timeout=60.0)
    except asyncio.TimeoutError:
        logger.error(f"Request timeout: {request.url}")
        raise HTTPException(
            status_code=504,
            detail="Request timeout - operasi memakan waktu terlalu lama"
        )

# Enable CORS untuk Laravel bisa akses
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==================== STARTUP EVENT ====================

@app.on_event("startup")
async def startup_event():
    logger.info("=" * 60)
    logger.info("M-Coffee ML Microservice Starting...")
    logger.info(f"Host: {Config.API_HOST}:{Config.API_PORT}")
    logger.info("=" * 60)
    
    # Test database connection saat startup
    try:
        from db.connection import DatabaseConnection
        
        # Test dengan query sederhana
        with DatabaseConnection.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT 1")
            cursor.fetchone()
            cursor.close()
            logger.info("[OK] Database connection successful")
            
    except Exception as e:
        logger.error(f"[WARNING] Startup check failed: {e}")
        logger.info("Server will start but database may not be available")

@app.on_event("shutdown")
async def shutdown_event():
    logger.info("=" * 60)
    logger.info("M-Coffee ML Microservice Shutting Down...")
    logger.info("=" * 60)

# ==================== ENDPOINTS ====================

@app.get("/")
async def root():
    """Root endpoint - Health check"""
    logger.info("Root endpoint accessed")
    return {
        "status": "online",
        "service": "M-Coffee ML Microservice",
        "version": "1.0.0",
        "timestamp": datetime.now().isoformat()
    }

@app.get("/health")
async def health():
    """Health check endpoint"""
    logger.info("Health check accessed")
    
    # Test database connection
    try:
        from db.connection import DatabaseConnection
        
        with DatabaseConnection.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT 1")
            cursor.fetchone()
            cursor.close()
            db_status = "connected"
            
    except Exception as e:
        db_status = f"error: {str(e)}"
    
    return {
        "status": "healthy",
        "database": db_status,
        "timestamp": datetime.now().isoformat()
    }

# ==================== ENDPOINT 1: PREDIKSI MENU FAVORIT ====================

@app.get("/api/v1/favorite-menu")
async def get_favorite_menu(
    start_date: str = Query(..., description="Format: YYYY-MM-DD"),
    end_date: str = Query(..., description="Format: YYYY-MM-DD")
):
    """
    Prediksi Menu Favorit berdasarkan frekuensi pembelian
    """
    logger.info("=" * 60)
    logger.info(f"[GET] /api/v1/favorite-menu")
    logger.info(f"  start_date: {start_date}")
    logger.info(f"  end_date: {end_date}")
    
    try:
        # Validasi tanggal lebih ketat
        start = datetime.strptime(start_date, '%Y-%m-%d')
        end = datetime.strptime(end_date, '%Y-%m-%d')
        
        if start > end:
            raise ValueError("start_date tidak boleh lebih besar dari end_date")
        
        if (end - start).days > 365:
            raise ValueError("Range tanggal tidak boleh lebih dari 365 hari")
        
        # Jalankan analyzer dengan timeout
        logger.info("[PROCESSING] Running FavoriteMenuAnalyzer...")
        result = await asyncio.wait_for(
            asyncio.to_thread(FavoriteMenuAnalyzer.analyze, start_date, end_date),
            timeout=45.0
        )
        
        logger.info(f"[SUCCESS] Response: success={result.get('success')}")
        logger.info("=" * 60)
        
        return result
        
    except asyncio.TimeoutError:
        logger.error("[TIMEOUT] Analyzer timeout")
        raise HTTPException(
            status_code=504, 
            detail="Analisis timeout - data terlalu besar atau query terlalu lama"
        )
    except ValueError as e:
        logger.error(f"[ERROR] Validation error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"[ERROR] {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500, 
            detail=f"Internal server error: {str(e)}"
        )

# ==================== ENDPOINT 2: IDENTIFIKASI POLA PEMBELIAN ====================

@app.get("/api/v1/purchase-pattern")
async def get_purchase_pattern(
    start_date: str = Query(..., description="Format: YYYY-MM-DD"),
    end_date: str = Query(..., description="Format: YYYY-MM-DD")
):
    """
    Identifikasi Pola Pembelian menggunakan Market Basket Analysis
    """
    logger.info("=" * 60)
    logger.info(f"[GET] /api/v1/purchase-pattern")
    logger.info(f"  start_date: {start_date}")
    logger.info(f"  end_date: {end_date}")
    
    try:
        # Validasi tanggal
        start = datetime.strptime(start_date, '%Y-%m-%d')
        end = datetime.strptime(end_date, '%Y-%m-%d')
        
        if start > end:
            raise ValueError("start_date tidak boleh lebih besar dari end_date")
        
        if (end - start).days > 365:
            raise ValueError("Range tanggal tidak boleh lebih dari 365 hari")
        
        # Jalankan analyzer dengan timeout
        logger.info("[PROCESSING] Running PurchasePatternAnalyzer...")
        result = await asyncio.wait_for(
            asyncio.to_thread(PurchasePatternAnalyzer.analyze_bundling, start_date, end_date),
            timeout=45.0
        )
        
        logger.info(f"[SUCCESS] Response: success={result.get('success')}")
        logger.info("=" * 60)
        
        return result
        
    except asyncio.TimeoutError:
        logger.error("[TIMEOUT] Analyzer timeout")
        raise HTTPException(
            status_code=504, 
            detail="Analisis timeout - data terlalu besar atau query terlalu lama"
        )
    except ValueError as e:
        logger.error(f"[ERROR] Validation error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"[ERROR] {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500, 
            detail=f"Internal server error: {str(e)}"
        )

# ==================== ENDPOINT 3: PREDIKSI TREN PENJUALAN ====================

@app.get("/api/v1/sales-forecast")
async def get_sales_forecast(
    product_id: int = Query(None, description="ID produk (None untuk semua produk)"),
    forecast_days: int = Query(30, description="Jumlah hari prediksi (default: 30)")
):
    """
    Prediksi Tren Penjualan menggunakan Time Series Forecasting (ARIMA)
    """
    logger.info("=" * 60)
    logger.info(f"[GET] /api/v1/sales-forecast")
    logger.info(f"  product_id: {product_id}")
    logger.info(f"  forecast_days: {forecast_days}")
    
    try:
        # Validasi forecast_days
        if forecast_days <= 0 or forecast_days > 365:
            raise ValueError("forecast_days harus antara 1-365")
        
        # Jalankan analyzer dengan timeout lebih lama (ARIMA berat)
        logger.info("[PROCESSING] Running SalesForecastAnalyzer...")
        result = await asyncio.wait_for(
            asyncio.to_thread(SalesForecastAnalyzer.forecast, product_id, forecast_days),
            timeout=90.0  # ARIMA butuh waktu lebih lama
        )
        
        logger.info(f"[SUCCESS] Response: success={result.get('success')}")
        logger.info("=" * 60)
        
        return result
        
    except asyncio.TimeoutError:
        logger.error("[TIMEOUT] Forecast timeout")
        raise HTTPException(
            status_code=504, 
            detail="Prediksi timeout - model ARIMA memakan waktu terlalu lama"
        )
    except ValueError as e:
        logger.error(f"[ERROR] Validation error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"[ERROR] {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500, 
            detail=f"Internal server error: {str(e)}"
        )

# ==================== ERROR HANDLERS ====================

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    logger.error(f"HTTP Exception: {exc.status_code} - {exc.detail}")
    return {
        "success": False,
        "error": exc.detail,
        "status_code": exc.status_code,
        "timestamp": datetime.now().isoformat()
    }

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    logger.error(f"Unhandled Exception: {str(exc)}", exc_info=True)
    return {
        "success": False,
        "error": "Internal server error",
        "detail": str(exc),
        "status_code": 500,
        "timestamp": datetime.now().isoformat()
    }

if __name__ == "__main__":
    import uvicorn
    logger.info("[STARTING] Uvicorn server...")
    uvicorn.run(
        app,
        host=Config.API_HOST,
        port=Config.API_PORT,
        timeout_keep_alive=75,
        limit_concurrency=10,
        limit_max_requests=1000
    )