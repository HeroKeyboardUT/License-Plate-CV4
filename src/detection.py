import cv2
import os
import numpy as np
from ultralytics import YOLO

class YOLODetector:
    def __init__(self, model_path='models/license_plate.pt'):
        print(f"Loading YOLO model: {model_path}...")
        try:
            self.model = YOLO(model_path)
        except Exception as e:
            print(f"Lỗi khi load model: {e}")

    def detect(self, frame, save_dir=None):
                                            
        results = self.model(frame, conf=0.2, imgsz=640, verbose=False)
        detections = []
        for r in results:
            boxes = r.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                conf = float(box.conf[0].cpu().numpy())
                cls_id = int(box.cls[0].cpu().numpy())
                detections.append({
                    "bbox": (x1, y1, x2, y2),
                    "confidence": conf,
                    "class_id": cls_id
                })
        return detections

class TraditionalCVDetector:
    def __init__(self):
        print("Sử dụng Traditional CV Detector (OpenCV)...")

    def detect(self, frame, save_dir=None):
        if frame is None:
            return []

        h_orig, w_orig = frame.shape[:2]
        
        pad = 20
        padded_frame = cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        
        gray = cv2.cvtColor(padded_frame, cv2.COLOR_BGR2GRAY)
        
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        

        sobel_x = cv2.Sobel(blurred, cv2.CV_8U, 1, 0, ksize=3)
        ret, thresh = cv2.threshold(sobel_x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        if save_dir:
            cv2.imwrite(os.path.join(save_dir, "cv_1_sobel_thresh.jpg"), thresh)
            

        kernel_connect = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 4))
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel_connect)
        

        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
        
        if save_dir:
            cv2.imwrite(os.path.join(save_dir, "cv_2_morph_blob.jpg"), opened)
        

        keypoints, _ = cv2.findContours(opened.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(keypoints, key=cv2.contourArea, reverse=True)[:15]
        
        detections = []
        candidates = []
        
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = cv2.contourArea(contour)
            bbox_area = w * h
            aspect_ratio = w / float(h) if h > 0 else 0
            extent = area / float(bbox_area) if bbox_area > 0 else 0

           

            if 1.0 < aspect_ratio < 5.5 and extent > 0.45:
                if (padded_frame.shape[0] * padded_frame.shape[1] * 0.005) < area < (padded_frame.shape[0] * padded_frame.shape[1] * 0.4):
                    cx = x + w/2
                    cy = y + h/2
                    center_dist = ((cx - w_orig/2)**2 + (cy - h_orig/2)**2) ** 0.5
                    
                    score = extent * area / (center_dist + 1)
                    
                    candidates.append({
                        "bbox": (x, y, x + w, y + h),
                        "score": score
                    })
        
        if candidates:
            best = max(candidates, key=lambda c: c["score"])
            
            x, y, x2, y2 = best["bbox"]
            rx = max(0, x - pad)
            ry = max(0, y - pad)
            rw = min(x2 - x, w_orig - rx)
            rh = min(y2 - y, h_orig - ry)
            
            detections.append({
                "bbox": (rx, ry, rx + rw, ry + rh),
                "confidence": 0.95,
                "class_id": 0
            })
        
        return detections
