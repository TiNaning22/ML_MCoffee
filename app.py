from fastapi import FastAPI, Query, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from datetime import datetime, timedelta
import asyncio
from models.favorite_menu import FavoriteMenuAnalyzer
from models.purchase_pattern import PurchasePatternAnalyzer
from models.sales_forecast import SalesForecastAnalyzer
from config import Config
from utils.logger import setup_logger
import logging

setup_logger()
logger = logging.getLogger(__name__)

app = FastAPI(
    title="M-Coffee ML Microservice",
    description="API untuk analisis ML: Menu Favorit, Pola Pembelian, Prediksi Tren",
    version="2.0.0"
)

@app.middleware("http")
async def timeout_middleware(request: Request, call_next):
    try:
        return await asyncio.wait_for(call_next(request), timeout=60.0)
    except asyncio.TimeoutError:
        logger.error(f"Request timeout: {request.url}")
        # Kembalikan JSONResponse agar tidak terjadi masalah pada middleware/handler
        return JSONResponse(
            status_code=504,
            content={
                "success": False,
                "message": "Request timeout - operasi memakan waktu terlalu lama",
                "timestamp": datetime.now().isoformat()
            }
        )

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==================== STARTUP/SHUTDOWN ====================

@app.on_event("startup")
async def startup_event():
    logger.info("=" * 60)
    logger.info("M-Coffee ML Microservice Starting...")
    logger.info(f"Host: {Config.API_HOST}:{Config.API_PORT}")
    logger.info("=" * 60)
    
    try:
        from db.connection import DatabaseConnection
        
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

# ==================== ROOT ENDPOINTS ====================

@app.get("/")
async def root():
    """Root endpoint - Health check"""
    return {
        "status": "online",
        "service": "M-Coffee ML Microservice",
        "version": "2.0.0",
        "timestamp": datetime.now().isoformat(),
        "endpoints": {
            "health": "/health",
            "date_info": "/api/v1/date-info",
            "favorite_menu": "/api/v1/favorite-menu",
            "purchase_pattern": "/api/v1/purchase-pattern",
            "sales_forecast": "/api/v1/sales-forecast"
        }
    }

@app.get("/health")
async def health():
    """Health check endpoint"""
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

# ==================== NEW: DATE INFO ENDPOINT ====================

@app.get("/api/v1/date-info")
async def get_date_info():
    """
    Get available date range dari database
    Gunakan endpoint ini untuk mengetahui range tanggal yang valid
    """
    logger.info("[GET] /api/v1/date-info")
    
    try:
        date_info = await asyncio.to_thread(
            FavoriteMenuAnalyzer.get_available_date_range
        )
        
        if not date_info:
            return JSONResponse(
                status_code=200,
                content={
                    "success": False,
                    "message": "Tidak ada data transaksi di database",
                    "data": None
                }
            )
        
        return JSONResponse(
            status_code=200,
            content={
                "success": True,
                "message": "Date range berhasil diambil",
                "data": date_info,
                "suggestion": f"Gunakan start_date >= {date_info.get('min_date')} dan end_date <= {date_info.get('max_date')}"
            }
        )
        
    except Exception as e:
        logger.error(f"[ERROR] {str(e)}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"success": False, "message": str(e)}
        )

# ==================== ENDPOINT 1: FAVORITE MENU ====================

@app.get("/api/v1/favorite-menu")
async def get_favorite_menu(
    start_date: str = Query(None, description="Format: YYYY-MM-DD (optional, auto-detect jika kosong)"),
    end_date: str = Query(None, description="Format: YYYY-MM-DD (optional, auto-detect jika kosong)")
):
    logger.info("=" * 60)
    logger.info(f"[GET] /api/v1/favorite-menu")
    logger.info(f"  start_date: {start_date or 'AUTO'}")
    logger.info(f"  end_date: {end_date or 'AUTO'}")
    
    try:
        # Jika salah satu kosong, set keduanya None untuk auto-detect
        if start_date is None or end_date is None:
            start_date = None
            end_date = None
        
        # Jalankan analyzer dengan timeout
        logger.info("[PROCESSING] Running FavoriteMenuAnalyzer...")
        result = await asyncio.wait_for(
            asyncio.to_thread(FavoriteMenuAnalyzer.analyze, start_date, end_date),
            timeout=45.0
        )
        
        logger.info(f"[SUCCESS] Response: success={result.get('success')}")
        logger.info("=" * 60)
        
        return JSONResponse(status_code=200, content=result)
        
    except asyncio.TimeoutError:
        logger.error("[TIMEOUT] Analyzer timeout")
        return JSONResponse(
            status_code=504,
            content={"success": False, "message": "Analisis timeout - data terlalu besar atau query terlalu lama"}
        )
    except Exception as e:
        logger.error(f"[ERROR] {str(e)}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"success": False, "message": f"Internal server error: {str(e)}"}
        )

# ==================== ENDPOINT 2: PURCHASE PATTERN ====================

@app.get("/api/v1/purchase-pattern")
async def get_purchase_pattern(
    start_date: str = Query(None, description="Format: YYYY-MM-DD (optional)"),
    end_date: str = Query(None, description="Format: YYYY-MM-DD (optional)")
):
    logger.info("=" * 60)
    logger.info(f"[GET] /api/v1/purchase-pattern")
    logger.info(f"  start_date: {start_date or 'AUTO'}")
    logger.info(f"  end_date: {end_date or 'AUTO'}")
    
    try:
        # Auto-detect jika kosong (jalankan di thread supaya tidak blok event loop)
        if start_date is None or end_date is None:
            date_info = await asyncio.to_thread(FavoriteMenuAnalyzer.get_available_date_range)
            if date_info and isinstance(date_info, dict):
                start_date = date_info.get('min_date')
                end_date = date_info.get('max_date')
                logger.info(f"Auto-detected: {start_date} to {end_date}")
            else:
                logger.error("Tidak ada data transaksi di database (date_info invalid)")
                return JSONResponse(status_code=400, content={
                    "success": False,
                    "message": "Tidak ada data transaksi di database"
                })
        
        # Validasi tanggal
        start = datetime.strptime(start_date, '%Y-%m-%d')
        end = datetime.strptime(end_date, '%Y-%m-%d')
        
        if start > end:
            logger.error("start_date lebih besar dari end_date")
            return JSONResponse(status_code=400, content={"success": False, "message": "start_date tidak boleh lebih besar dari end_date"})
        
        # Jalankan analyzer dengan timeout
        logger.info("[PROCESSING] Running PurchasePatternAnalyzer...")
        result = await asyncio.wait_for(
            asyncio.to_thread(PurchasePatternAnalyzer.analyze_bundling, start_date, end_date),
            timeout=45.0
        )
        
        logger.info(f"[SUCCESS] Response: success={result.get('success')}")
        logger.info("=" * 60)
        
        return JSONResponse(status_code=200, content=result)
        
    except asyncio.TimeoutError:
        logger.error("[TIMEOUT] Analyzer timeout")
        return JSONResponse(
            status_code=504,
            content={"success": False, "message": "Analisis timeout - data terlalu besar atau query terlalu lama"}
        )
    except ValueError as e:
        logger.error(f"[ERROR] Validation error: {str(e)}")
        return JSONResponse(status_code=400, content={"success": False, "message": str(e)})
    except Exception as e:
        logger.error(f"[ERROR] {str(e)}", exc_info=True)
        return JSONResponse(status_code=500, content={"success": False, "message": f"Internal server error: {str(e)}"})

# ==================== ENDPOINT 3: SALES FORECAST ====================

@app.get("/api/v1/sales-forecast")
async def get_sales_forecast(
    product_id: int = Query(None, description="ID produk (None untuk semua produk)"),
    forecast_days: int = Query(30, description="Jumlah hari prediksi (default: 30)")
):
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
            timeout=90.0
        )
        
        logger.info(f"[SUCCESS] Response: success={result.get('success')}")
        logger.info("=" * 60)
        
        return JSONResponse(status_code=200, content=result)
        
    except asyncio.TimeoutError:
        logger.error("[TIMEOUT] Forecast timeout")
        return JSONResponse(
            status_code=504,
            content={"success": False, "message": "Prediksi timeout - model ARIMA memakan waktu terlalu lama"}
        )
    except ValueError as e:
        logger.error(f"[ERROR] Validation error: {str(e)}")
        return JSONResponse(status_code=400, content={"success": False, "message": str(e)})
    except Exception as e:
        logger.error(f"[ERROR] {str(e)}", exc_info=True)
        return JSONResponse(status_code=500, content={"success": False, "message": f"Internal server error: {str(e)}"})

# ==================== ERROR HANDLERS ====================

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    logger.error(f"HTTP Exception: {exc.status_code} - {exc.detail}")
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "success": False,
            "error": exc.detail,
            "status_code": exc.status_code,
            "timestamp": datetime.now().isoformat()
        }
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    logger.error(f"Unhandled Exception: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": "Internal server error",
            "detail": str(exc),
            "status_code": 500,
            "timestamp": datetime.now().isoformat()
        }
    )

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
