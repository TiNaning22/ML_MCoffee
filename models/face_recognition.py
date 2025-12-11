import face_recognition
import numpy as np
import cv2
import base64
import io
from PIL import Image
import pickle
import os
import logging

logger = logging.getLogger(__name__)

class FacialRecognitionEngine:
    """Engine untuk facial recognition dan embedding"""
    
    # Threshold untuk similarity (0-1, lebih tinggi = lebih strict)
    MATCH_THRESHOLD = 0.6
    
    @staticmethod
    def extract_face_encoding(image_path_or_bytes) -> np.ndarray:
        """
        Extract face encoding dari image
        
        Args:
            image_path_or_bytes: Path ke file atau bytes dari image
            
        Returns: 
            Face encoding (128-dimensional numpy array)
        """
        try:
            logger.info("🔍 Extracting face encoding...")
            
            # Load image
            if isinstance(image_path_or_bytes, str):
                # Dari file path
                image = face_recognition. load_image_file(image_path_or_bytes)
            else:
                # Dari bytes (upload)
                image = Image.open(io.BytesIO(image_path_or_bytes))
                image = np.array(image)
            
            # Get face encodings
            face_encodings = face_recognition. face_encodings(image)
            
            if not face_encodings:
                logger.warning("⚠️ No face detected in image")
                return None
            
            # Return first face encoding
            logger.info("✅ Face encoding extracted successfully")
            return face_encodings[0]
            
        except Exception as e:
            logger.error(f"❌ Error extracting face encoding: {e}")
            raise Exception(f"Failed to extract face encoding: {e}")
    
    @staticmethod
    def compare_faces(known_encoding:  np.ndarray, test_encoding: np.ndarray) -> float:
        """
        Bandingkan 2 face encoding
        
        Args:
            known_encoding: Encoding dari database
            test_encoding: Encoding dari input baru
            
        Returns: 
            Similarity score (0-1, 1 = identical)
        """
        try: 
            # Calculate euclidean distance
            distance = np.linalg.norm(known_encoding - test_encoding)
            
            # Convert distance to similarity score (0-1)
            # Smaller distance = higher similarity
            similarity = 1 - (distance / 2. 0)  # Normalize to 0-1
            similarity = max(0, min(1, similarity))  # Clamp to 0-1
            
            return round(float(similarity), 4)
            
        except Exception as e:
            logger.error(f"❌ Error comparing faces: {e}")
            return 0.0
    
    @staticmethod
    def encoding_to_bytes(encoding: np.ndarray) -> bytes:
        """Convert numpy encoding ke bytes untuk simpan di DB"""
        return pickle.dumps(encoding)
    
    @staticmethod
    def bytes_to_encoding(encoding_bytes: bytes) -> np.ndarray:
        """Convert bytes dari DB ke numpy encoding"""
        return pickle.loads(encoding_bytes)