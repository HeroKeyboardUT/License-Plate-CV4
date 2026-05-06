import cv2
import os
import shutil
import numpy as np
import re

def format_plate(text):
    if not text:
        return text
    
    clean = re.sub(r'[^A-Z0-9]', '', text.upper())
    
    if len(clean) >= 7:
        return f"{clean[:4]}-{clean[4:]}"
    
    return clean

def non_max_suppression(detections, iou_threshold=0.4):
           
    if not detections:
        return []

    bboxes = []
    scores = []
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        bboxes.append([x1, y1, x2 - x1, y2 - y1])
        scores.append(float(det["confidence"]))

    indices = cv2.dnn.NMSBoxes(bboxes, scores, score_threshold=0.0, nms_threshold=iou_threshold)

    if len(indices) > 0:
        if isinstance(indices[0], (list, np.ndarray)):
            indices = [i[0] for i in indices]
        else:
            indices = [i for i in indices]
        
        return [detections[i] for i in indices]
    
    return []

def clear_directory(directory_path):
           
    if not os.path.exists(directory_path):
        return
        
    print(f"Đang làm sạch thư mục: {directory_path}...")
    for filename in os.listdir(directory_path):
        file_path = os.path.join(directory_path, filename)
        try:
            if os.path.isfile(file_path) or os.path.islink(file_path):
                os.unlink(file_path)
            elif os.path.isdir(file_path):
                shutil.rmtree(file_path)
        except Exception as e:
            print(f'Lỗi khi xóa {file_path}: {e}')

def draw_results(frame, bbox, text, conf, color=(0, 255, 0)):
           
    x1, y1, x2, y2 = bbox
    
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    
    label = f"{text} ({conf:.2f})"
    (label_width, label_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    
    cv2.rectangle(frame, (x1, max(0, y1 - label_height - baseline)), (x1 + label_width, max(0, y1)), color, -1)
    
    cv2.putText(frame, label, (x1, max(0, y1 - baseline)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    
    return frame
