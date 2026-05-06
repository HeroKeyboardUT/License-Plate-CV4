import cv2
import numpy as np
import os

def convert_to_grayscale(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

def denoise_image(image):
                                                                          
    return cv2.GaussianBlur(image, (3, 3), 0)

def enhance_contrast(image):
                                                              
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    return clahe.apply(image)

def preprocess_image(image, save_dir=None, prefix=""):
           
    gray = convert_to_grayscale(image)
    denoised = denoise_image(gray)
    enhanced = enhance_contrast(denoised)
    
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        cv2.imwrite(os.path.join(save_dir, f"{prefix}1_original.jpg"), image)
        cv2.imwrite(os.path.join(save_dir, f"{prefix}2_grayscale.jpg"), gray)
        cv2.imwrite(os.path.join(save_dir, f"{prefix}3_denoised.jpg"), denoised)
        cv2.imwrite(os.path.join(save_dir, f"{prefix}4_enhanced.jpg"), enhanced)
        
    return enhanced
