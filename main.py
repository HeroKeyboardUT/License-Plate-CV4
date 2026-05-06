import cv2
import os
import argparse
import time
from src.preprocessing import preprocess_image, convert_to_grayscale
from src.detection import YOLODetector, TraditionalCVDetector
from src.geometry import find_corners, apply_warp_perspective
from src.ocr import LicensePlateOCR
from src.utils import draw_results, clear_directory, non_max_suppression, format_plate

def process_pipeline(input_path, output_path, method='yolo', report_dir="results/report_images"):
    print(f"Khởi tạo các module (Method: {method.upper()} & PARSeq)...")
    
    if method == 'yolo':
        detector = YOLODetector('models/license_plate.pt')
    else:
        detector = TraditionalCVDetector()
        
    ocr = LicensePlateOCR()
    
    clear_directory(report_dir)
    os.makedirs(report_dir, exist_ok=True)
    
    is_video = input_path.lower().endswith(('.mp4', '.avi', '.mov'))
    
    if not is_video:
        print(f"Bắt đầu xử lý ảnh: {input_path}")
        frame = cv2.imread(input_path)
        if frame is None:
            print(f"Lỗi: Không thể tải ảnh {input_path}")
            return
            
        process_frame(frame, detector, ocr, report_dir, save_intermediates=True)
        cv2.imwrite(output_path, frame)
        print(f"Đã lưu kết quả tại: {output_path}")
        
    else:
        print(f"Bắt đầu xử lý video: {input_path}")
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            print(f"Lỗi: Không thể mở video {input_path}")
            return
            
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
        
        frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            start_time = time.time()
            
            save_intermediates = (frame_idx < 3)
            
            process_frame(frame, detector, ocr, report_dir, save_intermediates, frame_idx)
            
            fps_val = 1.0 / (time.time() - start_time)
            cv2.putText(frame, f"FPS: {fps_val:.1f}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            out.write(frame)
            frame_idx += 1
            
        cap.release()
        out.release()
        print(f"Đã xử lý xong video. Kết quả tại: {output_path}")

def process_frame(frame, detector, ocr, report_dir, save_intermediates=False, frame_idx=0):
                                
    detections = detector.detect(frame, save_dir=report_dir if save_intermediates else None)
    
    detections = non_max_suppression(detections, iou_threshold=0.4)
    
    if len(detections) == 0:
        print(f"CẢNH BÁO: Không phát hiện thấy biển số nào trong frame {frame_idx}.")
    else:
        print(f"Phát hiện {len(detections)} vùng tiềm năng trong frame {frame_idx}.")
    
    for i, det in enumerate(detections):
        x1, y1, x2, y2 = det["bbox"]
        
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
        
        plate_img = frame[y1:y2, x1:x2]
        if plate_img.size == 0:
            continue
            
        prefix = f"frame_{frame_idx}_plate_{i}_" if save_intermediates else ""
        
        enhanced_plate = preprocess_image(plate_img, save_dir=report_dir if save_intermediates else None, prefix=prefix)
        
        gray_plate = convert_to_grayscale(plate_img)
        corners = find_corners(enhanced_plate)
        warped_plate = apply_warp_perspective(gray_plate, corners)
        
        if save_intermediates:
            cv2.imwrite(os.path.join(report_dir, f"{prefix}5_warped.jpg"), warped_plate)
            
        text, conf_ocr = ocr.read_text(warped_plate)
        if not text:
            text = "Unknown"
        
        print(f"  -> {text} (Confidence: {conf_ocr:.2f})")
            
        draw_results(frame, det["bbox"], text, det["confidence"])
        
    if save_intermediates:
        full_frame_path = os.path.join(report_dir, f"frame_{frame_idx}_full_result.jpg")
        cv2.imwrite(full_frame_path, frame)

import json

def run_evaluation(mode, limit=None):
    if mode == 'test':
        img_dir = 'data/greenParking_dataset/test'
        json_path = 'data/test_labels.json'
    elif mode == 'val':
        img_dir = 'data/greenParking_dataset/valid'
        json_path = 'data/valid_labels.json'
    else:
        print(f"Lỗi: Mode {mode} không hợp lệ.")
        return

    if not os.path.exists(json_path):
        print(f"Lỗi: Không tìm thấy file nhãn {json_path}")
        return
    if not os.path.exists(img_dir):
        print(f"Lỗi: Không tìm thấy thư mục ảnh {img_dir}")
        return

    with open(json_path, 'r', encoding='utf-8') as f:
        gt_labels = json.load(f)

    
    yolo_det = YOLODetector('models/license_plate.pt')
    trad_det = TraditionalCVDetector()
    ocr = LicensePlateOCR()

    methods = ['yolo', 'cv']
    stats = {m: {'tp': 0, 'detections': 0, 'total': 0} for m in methods}
    
    failed_dir = "results/output_failed"
    for m in methods:
        clear_directory(os.path.join(failed_dir, m))
        os.makedirs(os.path.join(failed_dir, m), exist_ok=True)

    img_names = list(gt_labels.keys())
    if limit:
        img_names = img_names[:limit]
        print(f"Đang chạy thử nghiệm với giới hạn: {limit} ảnh.")

    total_images = len(img_names)
    print(f"--- Bắt đầu đánh giá trên tập {mode.upper()} ({total_images} ảnh) ---")

    for idx, img_name in enumerate(img_names):
        img_path = os.path.join(img_dir, img_name)
        orig_frame = cv2.imread(img_path)
        if orig_frame is None:
            continue
        
        gt_text = gt_labels[img_name]
        print(f"[{idx+1}/{total_images}] Xử lý: {img_name} (GT: {gt_text})")

        for m in methods:
            detector = yolo_det if m == 'yolo' else trad_det
            frame_copy = orig_frame.copy()
            
            detections = detector.detect(frame_copy)
            detections = non_max_suppression(detections, iou_threshold=0.4)
            
            found_correct = False
            best_pred = "NONE"
            
            if len(detections) > 0:
                stats[m]['detections'] += 1
                
                for det in detections:
                    x1, y1, x2, y2 = det["bbox"]
                    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(frame_copy.shape[1], x2), min(frame_copy.shape[0], y2)
                    plate_img = frame_copy[y1:y2, x1:x2]
                    
                    if plate_img.size == 0: continue
                    
                    enhanced = preprocess_image(plate_img)
                    gray = convert_to_grayscale(plate_img)
                    corners = find_corners(enhanced)
                    warped = apply_warp_perspective(gray, corners)
                    
                    pred_text, _ = ocr.read_text(warped)
                    draw_results(frame_copy, det["bbox"], pred_text, det["confidence"])
                    
                    if pred_text == gt_text:
                        found_correct = True
                        best_pred = pred_text
                        break
                    else:
                        best_pred = pred_text

            if found_correct:
                stats[m]['tp'] += 1
            else:
                filename_base = os.path.splitext(img_name)[0]

                cv2.imwrite(os.path.join(failed_dir, m, f"{filename_base}_PRED_{best_pred}_GT_{gt_text}.jpg"), frame_copy)

                cv2.imwrite(os.path.join(failed_dir, m, f"{filename_base}_ORIGINAL.jpg"), orig_frame)

            stats[m]['total'] += 1

    print("\n" + "="*50)
    print(f"{'METHOD':<10} | {'ACC':<8} | {'PREC':<8} | {'RECALL':<8} | {'F1':<8}")
    print("-" * 50)
    
    for m in methods:
        tp = stats[m]['tp']
        found = stats[m]['detections']
        total = stats[m]['total']
        
        acc = tp / total if total > 0 else 0
        precision = tp / found if found > 0 else 0
        recall = tp / total if total > 0 else 0 # Vì mỗi ảnh có 1 biển đúng
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        print(f"{m.upper():<10} | {acc:.2%} | {precision:.2%} | {recall:.2%} | {f1:.4f}")
    print("="*50)
    print(f"Ảnh sai đã được lưu vào: {failed_dir}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Hệ thống nhận diện biển số xe (LPR) - BTL4")
    parser.add_argument('--input', type=str, default='assets/raw/sample.mp4', help='Đường dẫn tới ảnh/video')
    parser.add_argument('--output', type=str, default='results/output.mp4', help='Đường dẫn lưu kết quả')
    parser.add_argument('--method', type=str, default='yolo', choices=['yolo', 'cv'], help='Phương pháp: yolo hoặc cv')
    parser.add_argument('--mode', type=str, choices=['test', 'val'], help='Chế độ đánh giá trên tập dữ liệu')
    parser.add_argument('--limit', type=int, help='Giới hạn số ảnh đánh giá')
    
    args = parser.parse_args()
    
    if args.mode:
        run_evaluation(args.mode, args.limit)
    else:
        if not os.path.exists(args.input):
            print(f"CẢNH BÁO: Không tìm thấy file {args.input}.")
        else:
            process_pipeline(args.input, args.output, method=args.method)
