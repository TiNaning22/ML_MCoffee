from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import pymysql
import json
import logging
from datetime import datetime
from facial_recognition import FacialRecognitionEngine

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Facial Recognition Service",
    description="API untuk facial recognition dan biometric verification",
    version="1.0.0"
)

# Enable CORS untuk Laravel
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==================== DATABASE CONNECTION ====================

class FaceDB:
    """Database connection untuk facial biometrics"""
    
    def __init__(self, host='localhost', user='root', password='', db='restaurant_db'):
        self.host = host
        self.user = user
        self.password = password
        self.db = db
    
    def get_connection(self):
        return pymysql.connect(
            host=self.host,
            user=self.user,
            password=self.password,
            database=self.db,
            charset='utf8mb4',
            cursorclass=pymysql. cursors.DictCursor
        )
    
    def get_user_face_embedding(self, user_id: int):
        """Get face embedding dari database"""
        try:
            conn = self.get_connection()
            cursor = conn.cursor()
            
            query = "SELECT face_embedding FROM users WHERE id = %s"
            cursor. execute(query, (user_id,))
            result = cursor. fetchone()
            
            cursor.close()
            conn.close()
            
            if result and result['face_embedding']:
                return FacialRecognitionEngine.bytes_to_encoding(result['face_embedding'])
            return None
            
        except Exception as e: 
            logger.error(f"Database error: {e}")
            raise
    
    def get_all_user_embeddings(self):
        """Get semua face embedding dari database"""
        try: 
            conn = self.get_connection()
            cursor = conn.cursor()
            
            query = """
                SELECT id, name, email, face_embedding 
                FROM users 
                WHERE face_embedding IS NOT NULL 
                AND is_active = 1
            """
            cursor.execute(query)
            results = cursor.fetchall()
            
            cursor.close()
            conn.close()
            
            embeddings = []
            for user in results:
                if user['face_embedding']:
                    embeddings.append({
                        'user_id': user['id'],
                        'name': user['name'],
                        'email': user['email'],
                        'embedding': FacialRecognitionEngine.bytes_to_encoding(user['face_embedding'])
                    })
            
            return embeddings
            
        except Exception as e:
            logger.error(f"Database error: {e}")
            raise
    
    def save_face_embedding(self, user_id: int, embedding_bytes: bytes):
        """Simpan face embedding ke database"""
        try:
            conn = self.get_connection()
            cursor = conn.cursor()
            
            query = """
                UPDATE users 
                SET face_embedding = %s, face_enrolled_at = NOW()
                WHERE id = %s
            """
            cursor.execute(query, (embedding_bytes, user_id))
            conn.commit()
            
            cursor.close()
            conn.close()
            
            logger.info(f"✅ Face embedding saved for user {user_id}")
            return True
            
        except Exception as e: 
            logger.error(f"Database error: {e}")
            raise

# Initialize DB
db = FaceDB()

# ==================== ENDPOINTS ====================

@app.get("/")
async def root():
    return {
        "status": "online",
        "service": "Facial Recognition Microservice",
        "version":  "1.0.0",
        "timestamp": datetime.now().isoformat()
    }

@app.get("/health")
async def health():
    return {"status": "healthy"}

# ==================== ENDPOINT 1: ENROLL FACE (REGISTRASI WAJAH) ====================

@app.post("/api/v1/facial/enroll")
async def enroll_face(
    user_id: int,
    file: UploadFile = File(...)
):
    """
    Registrasi/enroll wajah user
    
    **Query Parameters:**
    - user_id: ID user yang akan mendaftar wajah
    
    **Request:**
    - file: Image file dari face (JPEG/PNG)
    
    **Response:**
    - Success/error dengan embedding status
    """
    try: 
        logger.info(f"📸 Enrolling face for user {user_id}...")
        
        # Read file
        image_bytes = await file.read()
        
        # Extract face encoding
        encoding = FacialRecognitionEngine.extract_face_encoding(image_bytes)
        
        if encoding is None:
            raise HTTPException(
                status_code=400,
                detail="Tidak ada wajah terdeteksi dalam gambar.  Pastikan wajah jelas dan terang."
            )
        
        # Convert ke bytes
        encoding_bytes = FacialRecognitionEngine.encoding_to_bytes(encoding)
        
        # Simpan ke database
        db.save_face_embedding(user_id, encoding_bytes)
        
        return {
            "success": True,
            "message": "Wajah berhasil didaftarkan",
            "user_id": user_id,
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"❌ Error enrolling face: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# ==================== ENDPOINT 2: VERIFY FACE (LOGIN DENGAN WAJAH) ====================

@app.post("/api/v1/facial/verify")
async def verify_face(
    file: UploadFile = File(...)
):
    """
    Verifikasi wajah untuk login
    
    **Request:**
    - file: Image file dari face (JPEG/PNG)
    
    **Response:**
    - Matched user ID, name, dan similarity score jika cocok
    """
    try: 
        logger.info("🔐 Verifying face for login...")
        
        # Read file
        image_bytes = await file. read()
        
        # Extract face encoding dari input
        test_encoding = FacialRecognitionEngine.extract_face_encoding(image_bytes)
        
        if test_encoding is None: 
            raise HTTPException(
                status_code=400,
                detail="Tidak ada wajah terdeteksi.  Pastikan wajah jelas dan terang."
            )
        
        # Get semua user embeddings dari database
        user_embeddings = db.get_all_user_embeddings()
        
        if not user_embeddings:
            raise HTTPException(
                status_code=404,
                detail="Belum ada user yang mendaftar wajah"
            )
        
        logger.info(f"📊 Comparing against {len(user_embeddings)} enrolled faces...")
        
        # Cari matching face
        best_match = None
        best_score = 0.0
        threshold = FacialRecognitionEngine. MATCH_THRESHOLD
        
        for user in user_embeddings: 
            similarity = FacialRecognitionEngine.compare_faces(
                user['embedding'],
                test_encoding
            )
            
            logger.debug(f"  {user['name']}: {similarity:.4f}")
            
            if similarity > best_score:
                best_score = similarity
                if similarity >= threshold:
                    best_match = user
        
        if best_match: 
            logger.info(f"✅ Face matched! User:  {best_match['name']}, Score: {best_score:.4f}")
            return {
                "success": True,
                "message": "Wajah cocok, login berhasil",
                "user_id": best_match['user_id'],
                "user_name": best_match['name'],
                "user_email": best_match['email'],
                "similarity_score": best_score,
                "timestamp": datetime.now().isoformat()
            }
        else:
            logger. warning(f"❌ Face not recognized. Best score: {best_score:.4f} (threshold: {threshold})")
            return {
                "success":  False,
                "message": f"Wajah tidak dikenali.  Skor kecocokan terbaik: {best_score:. 4f}",
                "best_similarity_score": best_score,
                "threshold": threshold,
                "timestamp":  datetime.now().isoformat()
            }
        
    except HTTPException as e:
        raise e
    except Exception as e: 
        logger.error(f"❌ Error verifying face:  {e}")
        raise HTTPException(status_code=500, detail=str(e))

# ==================== ENDPOINT 3: CHECK USER FACE STATUS ====================

@app.get("/api/v1/facial/status/{user_id}")
async def check_face_status(user_id: int):
    """
    Check apakah user sudah mendaftar wajah
    """
    try:
        embedding = db.get_user_face_embedding(user_id)
        
        return {
            "success": True,
            "user_id": user_id,
            "face_enrolled":  embedding is not None,
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"❌ Error checking face status: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__": 
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)