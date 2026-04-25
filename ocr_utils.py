import cv2
import numpy as np
import easyocr
import re

reader = easyocr.Reader(['en'], gpu=True)

def enhance_for_angles(img):
    """Handles tilt, glare, and low-light using Morphological transforms."""
    if img is None: return None
    
    # Convert to Grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 🌙 CLAHE for lighting consistency
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    gray = clahe.apply(gray)

    # 📐 Morphological 'Black Hat' to highlight the characters against the plate
    rect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 5))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, rect_kernel)
    
    # Edge detection to handle different angles
    grad_x = cv2.Sobel(blackhat, ddepth=cv2.CV_32F, dx=1, dy=0, ksize=-1)
    grad_x = np.absolute(grad_x)
    (min_val, max_val) = (np.min(grad_x), np.max(grad_x))
    grad_x = (255 * ((grad_x - min_val) / (max_val - min_val))).astype("uint8")
    
    # Blur and threshold to connect character components
    grad_x = cv2.GaussianBlur(grad_x, (5, 5), 0)
    thresh = cv2.threshold(grad_x, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    
    return thresh

def get_ocr_result(vehicle_crop):
    """Extracts plate text from a vehicle crop regardless of angle."""
    # Pre-process for OCR
    enhanced = enhance_for_angles(vehicle_crop)
    
    # OCR scan with 'rotation' edge case enabled
    results = reader.readtext(vehicle_crop, 
                             paragraph=False, 
                             rotation_info=[90, 180, 270]) # Handles side-angles
    
    if results:
        # Filter for alphanumeric (Indian plate style)
        best_match = max(results, key=lambda x: x[2])
        text = re.sub(r'[^A-Z0-9]', '', best_match[1].upper())
        return text, best_match[2]
    
    return "SEARCHING...", 0