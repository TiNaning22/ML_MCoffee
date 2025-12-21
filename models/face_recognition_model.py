import face_recognition
import numpy as np
import cv2
import base64
from io import BytesIO
from PIL import Image
from db.connection import DatabaseConnection
from datetime import datetime
import logging
import json

logger = logging.getLogger(__name__)

class FaceRecognitionModel:
    
    @staticmethod
    def decode_base64_image(base64_string: str) -> np.ndarray:
        """
        Decode base64 string menjadi numpy array (OpenCV format)
        
        Args:
            base64_string: Base64 encoded image (with or without data:image prefix)
        
        Returns:
            numpy.ndarray: Image dalam format BGR (OpenCV)
        """
        try:
            # Remove data:image/jpeg;base64, prefix jika ada
            if ',' in base64_string:
                base64_string = base64_string.split(',')[1]
            
            # Remove whitespace/newlines yang bisa menyebabkan error
            base64_string = base64_string.strip().replace('\n', '').replace('\r', '')
            
            # Decode base64
            image_data = base64.b64decode(base64_string)
            
            logger.info(f"Decoded image size: {len(image_data)} bytes")
            
            # Convert ke PIL Image dengan error handling untuk truncated files
            try:
                image = Image.open(BytesIO(image_data))
                # Force load image to detect truncation early
                image.load()
            except Exception as pil_error:
                # Jika PIL gagal, coba dengan OpenCV
                logger.warning(f"PIL failed, trying OpenCV: {pil_error}")
                nparr = np.frombuffer(image_data, np.uint8)
                image_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
                if image_bgr is None:
                    raise ValueError("Failed to decode image with both PIL and OpenCV")
                
                # Convert BGR to RGB
                image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
                return image_rgb
            
            # Convert ke RGB (face_recognition butuh RGB)
            image_rgb = np.array(image.convert('RGB'))
            
            logger.info(f"Image decoded successfully: shape={image_rgb.shape}")
            
            return image_rgb
            
        except Exception as e:
            logger.error(f"Error decoding base64 image: {e}", exc_info=True)
            raise ValueError(f"Invalid base64 image format: {e}")
    
    @staticmethod
    def register_face(user_id: int, base64_image: str) -> dict:
        """
        Register face encoding untuk user baru
        
        Args:
            user_id: ID user di database Laravel
            base64_image: Base64 encoded image dari webcam/upload
        
        Returns:
            dict: Response success/error dengan detail
        """
        try:
            logger.info(f"[REGISTER] Starting face registration for user_id: {user_id}")
            
            # Decode image
            image_rgb = FaceRecognitionModel.decode_base64_image(base64_image)
            
            # Detect faces
            face_locations = face_recognition.face_locations(image_rgb, model="hog")
            
            if len(face_locations) == 0:
                return {
                    "success": False,
                    "message": "Tidak ada wajah terdeteksi. Pastikan wajah terlihat jelas di kamera.",
                    "faces_detected": 0
                }
            
            if len(face_locations) > 1:
                return {
                    "success": False,
                    "message": "Terdeteksi lebih dari 1 wajah. Pastikan hanya ada 1 orang di frame.",
                    "faces_detected": len(face_locations)
                }
            
            # Generate face encoding
            face_encodings = face_recognition.face_encodings(image_rgb, face_locations)
            
            if len(face_encodings) == 0:
                return {
                    "success": False,
                    "message": "Gagal mengekstrak fitur wajah. Coba lagi dengan pencahayaan lebih baik.",
                    "faces_detected": 1
                }
            
            face_encoding = face_encodings[0]
            
            # Convert numpy array ke list untuk JSON serialization
            encoding_list = face_encoding.tolist()
            encoding_json = json.dumps(encoding_list)
            
            # Save ke database Laravel
            with DatabaseConnection.get_connection(use_dict_cursor=False) as conn:
                cursor = conn.cursor()
                
                # Check if user exists
                cursor.execute("SELECT id, name, email FROM users WHERE id = %s", (user_id,))
                user = cursor.fetchone()
                
                if not user:
                    return {
                        "success": False,
                        "message": f"User dengan ID {user_id} tidak ditemukan di database"
                    }
                
                # Update face encoding
                update_query = """
                    UPDATE users 
                    SET face_encoding = %s, 
                        face_registered_at = %s 
                    WHERE id = %s
                """
                cursor.execute(update_query, (encoding_json, datetime.now(), user_id))
                conn.commit()
                cursor.close()
            
            logger.info(f"[REGISTER] Success for user_id: {user_id}")
            
            return {
                "success": True,
                "message": "Wajah berhasil didaftarkan",
                "user_id": user_id,
                "user_name": user[1] if user else None,
                "faces_detected": 1,
                "encoding": encoding_json,
                "encoding_size": len(encoding_list),
                "registered_at": datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"[REGISTER ERROR] {str(e)}", exc_info=True)
            return {
                "success": False,
                "message": f"Error saat registrasi wajah: {str(e)}"
            }
    
    @staticmethod
    def authenticate_face(base64_image: str, tolerance: float = 0.6) -> dict:
        """
        Autentikasi user berdasarkan wajah
        
        Args:
            base64_image: Base64 encoded image dari webcam/upload
            tolerance: Threshold untuk face matching (default: 0.6, lower = stricter)
        
        Returns:
            dict: Response dengan user data jika match, atau error
        """
        try:
            logger.info("[AUTH] Starting face authentication")
            
            # Decode image
            image_rgb = FaceRecognitionModel.decode_base64_image(base64_image)
            
            # Detect faces
            face_locations = face_recognition.face_locations(image_rgb, model="hog")
            
            if len(face_locations) == 0:
                return {
                    "success": False,
                    "message": "Tidak ada wajah terdeteksi",
                    "authenticated": False
                }
            
            if len(face_locations) > 1:
                return {
                    "success": False,
                    "message": "Terdeteksi lebih dari 1 wajah",
                    "authenticated": False
                }
            
            # Generate face encoding untuk foto input
            face_encodings = face_recognition.face_encodings(image_rgb, face_locations)
            
            if len(face_encodings) == 0:
                return {
                    "success": False,
                    "message": "Gagal mengekstrak fitur wajah",
                    "authenticated": False
                }
            
            input_encoding = face_encodings[0]
            
            # Load semua face encodings dari database
            with DatabaseConnection.get_connection(use_dict_cursor=True) as conn:
                cursor = conn.cursor()
                
                query = """
                    SELECT id, name, email, role, outlet_id, face_encoding, is_active
                    FROM users 
                    WHERE face_encoding IS NOT NULL 
                        AND deleted_at IS NULL
                        AND is_active = 1
                """
                cursor.execute(query)
                users = cursor.fetchall()
                cursor.close()
            
            if len(users) == 0:
                return {
                    "success": False,
                    "message": "Tidak ada user yang terdaftar dengan face recognition",
                    "authenticated": False
                }
            
            logger.info(f"[AUTH] Comparing against {len(users)} registered faces")
            
            # Compare dengan semua registered faces
            best_match = None
            best_distance = float('inf')
            
            for user in users:
                try:
                    # Parse face encoding dari JSON
                    stored_encoding = np.array(json.loads(user['face_encoding']))
                    
                    # Calculate face distance
                    distance = face_recognition.face_distance([stored_encoding], input_encoding)[0]
                    
                    logger.info(f"[AUTH] User {user['id']} ({user['name']}): distance = {distance:.4f}")
                    
                    # Track best match
                    if distance < best_distance:
                        best_distance = distance
                        best_match = user
                        
                except Exception as e:
                    logger.warning(f"[AUTH] Error processing user {user['id']}: {e}")
                    continue
            
            # Check if best match is below tolerance
            if best_match and best_distance <= tolerance:
                logger.info(f"[AUTH] SUCCESS - Matched with user {best_match['id']} (distance: {best_distance:.4f})")
                
                return {
                    "success": True,
                    "message": "Autentikasi berhasil",
                    "authenticated": True,
                    "user": {
                        "id": best_match['id'],
                        "name": best_match['name'],
                        "email": best_match['email'],
                        "role": best_match['role'],
                        "outlet_id": best_match['outlet_id']
                    },
                    "confidence": float(1 - best_distance),  # Convert distance to confidence score
                    "distance": float(best_distance)
                }
            else:
                logger.info(f"[AUTH] FAILED - Best distance: {best_distance:.4f} (threshold: {tolerance})")
                
                return {
                    "success": False,
                    "message": "Wajah tidak dikenali atau tidak terdaftar",
                    "authenticated": False,
                    "best_distance": float(best_distance) if best_match else None,
                    "threshold": tolerance
                }
            
        except Exception as e:
            logger.error(f"[AUTH ERROR] {str(e)}", exc_info=True)
            return {
                "success": False,
                "message": f"Error saat autentikasi: {str(e)}",
                "authenticated": False
            }
    
    @staticmethod
    def delete_face_encoding(user_id: int) -> dict:
        """
        Hapus face encoding untuk user (untuk re-register)
        
        Args:
            user_id: ID user
        
        Returns:
            dict: Response success/error
        """
        try:
            with DatabaseConnection.get_connection(use_dict_cursor=False) as conn:
                cursor = conn.cursor()
                
                update_query = """
                    UPDATE users 
                    SET face_encoding = NULL, 
                        face_registered_at = NULL 
                    WHERE id = %s
                """
                cursor.execute(update_query, (user_id,))
                conn.commit()
                
                affected = cursor.rowcount
                cursor.close()
            
            if affected > 0:
                return {
                    "success": True,
                    "message": "Face encoding berhasil dihapus"
                }
            else:
                return {
                    "success": False,
                    "message": "User tidak ditemukan"
                }
                
        except Exception as e:
            logger.error(f"[DELETE ERROR] {str(e)}", exc_info=True)
            return {
                "success": False,
                "message": f"Error saat menghapus face encoding: {str(e)}"
            }
    
    @staticmethod
    def check_face_registered(user_id: int) -> dict:
        """
        Check apakah user sudah register face
        
        Args:
            user_id: ID user
        
        Returns:
            dict: Status registrasi
        """
        try:
            with DatabaseConnection.get_connection(use_dict_cursor=True) as conn:
                cursor = conn.cursor()
                
                query = """
                    SELECT 
                        id, 
                        name, 
                        email,
                        face_encoding IS NOT NULL as is_registered,
                        face_registered_at
                    FROM users 
                    WHERE id = %s
                """
                cursor.execute(query, (user_id,))
                user = cursor.fetchone()
                cursor.close()
            
            if not user:
                return {
                    "success": False,
                    "message": "User tidak ditemukan"
                }
            
            return {
                "success": True,
                "user_id": user['id'],
                "name": user['name'],
                "email": user['email'],
                "is_registered": bool(user['is_registered']),
                "registered_at": user['face_registered_at'].isoformat() if user['face_registered_at'] else None
            }
            
        except Exception as e:
            logger.error(f"[CHECK ERROR] {str(e)}", exc_info=True)
            return {
                "success": False,
                "message": f"Error: {str(e)}"
            }