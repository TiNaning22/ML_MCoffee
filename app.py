from fastapi import FastAPI, Query, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from datetime import datetime, timedelta
import asyncio
from models.favorite_menu import FavoriteMenuAnalyzer
from models.purchase_pattern import PurchasePatternAnalyzer
from models.sales_forecast import SalesForecastAnalyzer
from models.face_recognition_model import FaceRecognitionModel  # NEW
from schemas.response import FaceRegisterRequest, FaceAuthRequest, FaceDeleteRequest  # NEW
from config import Config
from utils.logger import setup_logger
import logging
from typing import List
from pydantic import BaseModel

class POSRecommendationRequest(BaseModel):
    product_ids: List[int]
    limit: int = 5

setup_logger()
logger = logging.getLogger(__name__)

app = FastAPI(
    title="M-Coffee ML Microservice",
    description="API untuk analisis ML: Menu Favorit, Pola Pembelian, Prediksi Tren, Face Recognition",
    version="3.0.0"
)

@app.middleware("http")
async def timeout_middleware(request: Request, call_next):
    try:
        return await asyncio.wait_for(call_next(request), timeout=60.0)
    except asyncio.TimeoutError:
        logger.error(f"Request timeout: {request.url}")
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
        "version": "3.0.0",
        "timestamp": datetime.now().isoformat(),
        "endpoints": {
            "health": "/health",
            "date_info": "/api/v1/date-info",
            "favorite_menu": "/api/v1/favorite-menu",
            "purchase_pattern": "/api/v1/purchase-pattern",
            "sales_forecast": "/api/v1/sales-forecast",
            "face_recognition": {
                "register": "/api/v1/face/register",
                "authenticate": "/api/v1/face/authenticate",
                "check": "/api/v1/face/check/{user_id}",
                "delete": "/api/v1/face/delete"
            }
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

# ==================== FACE RECOGNITION ENDPOINTS ====================

@app.post("/api/v1/face/register")
async def register_face(request: FaceRegisterRequest):
    """
    Register wajah user untuk face recognition login
    
    Body (JSON):
    {
        "user_id": 1,
        "image": "base64_encoded_image_string"
    }
    """
    logger.info("=" * 60)
    logger.info(f"[POST] /api/v1/face/register")
    logger.info(f"  user_id: {request.user_id}")
    
    try:
        result = await asyncio.to_thread(
            FaceRecognitionModel.register_face,
            request.user_id,
            request.image
        )
        
        status_code = 200 if result.get('success') else 400
        logger.info(f"[REGISTER] Result: {result.get('message')}")
        logger.info("=" * 60)
        
        return JSONResponse(status_code=status_code, content=result)
        
    except Exception as e:
        logger.error(f"[ERROR] {str(e)}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "message": f"Internal server error: {str(e)}"
            }
        )

@app.post("/api/v1/face/authenticate")
async def authenticate_face(request: FaceAuthRequest):
    """
    Autentikasi user berdasarkan wajah
    
    Body (JSON):
    {
        "image": "base64_encoded_image_string",
        "tolerance": 0.6  // optional, default 0.6 (lower = stricter)
    }
    
    Response jika berhasil:
    {
        "success": true,
        "authenticated": true,
        "user": {
            "id": 1,
            "name": "John Doe",
            "email": "john@example.com",
            "role": "cashier",
            "outlet_id": 1
        },
        "confidence": 0.85
    }
    """
    logger.info("=" * 60)
    logger.info(f"[POST] /api/v1/face/authenticate")
    logger.info(f"  tolerance: {request.tolerance}")
    
    try:
        result = await asyncio.to_thread(
            FaceRecognitionModel.authenticate_face,
            request.image,
            request.tolerance
        )
        
        status_code = 200 if result.get('success') else 401
        logger.info(f"[AUTH] Result: authenticated={result.get('authenticated')}")
        logger.info("=" * 60)
        
        return JSONResponse(status_code=status_code, content=result)
        
    except Exception as e:
        logger.error(f"[ERROR] {str(e)}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "authenticated": False,
                "message": f"Internal server error: {str(e)}"
            }
        )

@app.get("/api/v1/face/check/{user_id}")
async def check_face_registered(user_id: int):
    """
    Check apakah user sudah register face recognition
    """
    logger.info(f"[GET] /api/v1/face/check/{user_id}")
    
    try:
        result = await asyncio.to_thread(
            FaceRecognitionModel.check_face_registered,
            user_id
        )
        
        status_code = 200 if result.get('success') else 404
        return JSONResponse(status_code=status_code, content=result)
        
    except Exception as e:
        logger.error(f"[ERROR] {str(e)}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "message": f"Internal server error: {str(e)}"
            }
        )

@app.delete("/api/v1/face/delete")
async def delete_face_encoding(request: FaceDeleteRequest):
    """
    Hapus face encoding user (untuk re-register)
    
    Body (JSON):
    {
        "user_id": 1
    }
    """
    logger.info(f"[DELETE] /api/v1/face/delete")
    logger.info(f"  user_id: {request.user_id}")
    
    try:
        result = await asyncio.to_thread(
            FaceRecognitionModel.delete_face_encoding,
            request.user_id
        )
        
        status_code = 200 if result.get('success') else 404
        return JSONResponse(status_code=status_code, content=result)
        
    except Exception as e:
        logger.error(f"[ERROR] {str(e)}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "message": f"Internal server error: {str(e)}"
            }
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

        # ==================== MBA ENDPOINTS ====================

@app.post("/api/v1/mba/recommendations")
async def get_pos_recommendations(request: POSRecommendationRequest):
    """
    UNTUK POS: Real-time product recommendations
    
    Ketika kasir scan produk, endpoint ini akan memberikan rekomendasi
    produk lain yang sering dibeli bersamaan
    
    Body (JSON):
    {
        "product_ids": [1, 5, 8],  // IDs produk yang sudah di-scan
        "limit": 5                  // Optional, default 5
    }
    
    Response:
    {
        "success": true,
        "recommendations": [
            {
                "product_id": 12,
                "product_name": "Cappuccino",
                "confidence": 85.5,
                "lift": 2.3,
                "reason": "Sering dibeli dengan Espresso"
            }
        ]
    }
    """
    logger.info("=" * 60)
    logger.info(f"[POST] /api/v1/mba/recommendations")
    logger.info(f"  product_ids: {request.product_ids}")
    logger.info(f"  limit: {request.limit}")
    
    try:
        result = await asyncio.wait_for(
            asyncio.to_thread(
                PurchasePatternAnalyzer.get_product_recommendations,
                request.product_ids,
                request.limit
            ),
            timeout=10.0  # Fast response untuk POS
        )
        
        status_code = 200 if result.get('success') else 400
        logger.info(f"[SUCCESS] Found {len(result.get('recommendations', []))} recommendations")
        logger.info("=" * 60)
        
        return JSONResponse(status_code=status_code, content=result)
        
    except asyncio.TimeoutError:
        logger.error("[TIMEOUT] Recommendation timeout")
        return JSONResponse(
            status_code=504,
            content={
                "success": False,
                "recommendations": [],
                "message": "Request timeout"
            }
        )
    except Exception as e:
        logger.error(f"[ERROR] {str(e)}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "recommendations": [],
                "message": f"Internal server error: {str(e)}"
            }
        )


@app.get("/api/v1/mba/dashboard")
async def get_mba_dashboard(
    start_date: str = Query(None, description="Format: YYYY-MM-DD"),
    end_date: str = Query(None, description="Format: YYYY-MM-DD")
):
    """
    UNTUK DASHBOARD: MBA Summary untuk manajer/owner
    
    Memberikan analisis komprehensif tentang pola pembelian:
    - Bundling opportunities (untuk paket promo)
    - Top product combinations
    - Peak hours
    - Business insights
    
    Query params:
    - start_date: Optional (auto-detect jika kosong)
    - end_date: Optional (auto-detect jika kosong)
    
    Response:
    {
        "success": true,
        "data": {
            "period": {...},
            "statistics": {...},
            "bundling_opportunities": [...],
            "top_combinations": [...],
            "peak_hours": [...],
            "insights": [...]
        }
    }
    """
    logger.info("=" * 60)
    logger.info(f"[GET] /api/v1/mba/dashboard")
    logger.info(f"  start_date: {start_date or 'AUTO'}")
    logger.info(f"  end_date: {end_date or 'AUTO'}")
    
    try:
        result = await asyncio.wait_for(
            asyncio.to_thread(
                PurchasePatternAnalyzer.analyze_bundling_summary,
                start_date,
                end_date
            ),
            timeout=45.0
        )
        
        status_code = 200 if result.get('success') else 400
        logger.info(f"[SUCCESS] Response: success={result.get('success')}")
        logger.info("=" * 60)
        
        return JSONResponse(status_code=status_code, content=result)
        
    except asyncio.TimeoutError:
        logger.error("[TIMEOUT] Dashboard timeout")
        return JSONResponse(
            status_code=504,
            content={
                "success": False,
                "message": "Analisis timeout - data terlalu besar",
                "data": None
            }
        )
    except Exception as e:
        logger.error(f"[ERROR] {str(e)}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "message": f"Internal server error: {str(e)}",
                "data": None
            }
        )


# DEPRECATED: Endpoint lama untuk backward compatibility
# @app.get("/api/v1/purchase-pattern")
# async def get_purchase_pattern_deprecated(
#     start_date: str = Query(None),
#     end_date: str = Query(None)
# ):
#     """
#     DEPRECATED: Gunakan /api/v1/mba/dashboard sebagai gantinya
#     """
#     logger.warning("[DEPRECATED] /api/v1/purchase-pattern called, redirecting to new endpoint")
#     return await get_mba_dashboard(start_date, end_date)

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


@app.get("/api/v1/date-info")
async def get_date_info():
    logger.info("[GET] /api/v1/date-info")
    try:
        date_info = await asyncio.to_thread(FavoriteMenuAnalyzer.get_available_date_range)
        if not date_info:
            return JSONResponse(status_code=200, content={
                "success": False,
                "message": "Tidak ada data transaksi di database",
                "data": None
            })
        return JSONResponse(status_code=200, content={
            "success": True,
            "message": "Date range berhasil diambil",
            "data": date_info,
            "suggestion": f"Gunakan start_date >= {date_info.get('min_date')} dan end_date <= {date_info.get('max_date')}"
        })
    except Exception as e:
        logger.error(f"[ERROR] {str(e)}", exc_info=True)
        return JSONResponse(status_code=500, content={"success": False, "message": str(e)})

# ... (favorite-menu, purchase-pattern, sales-forecast endpoints tetap sama)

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