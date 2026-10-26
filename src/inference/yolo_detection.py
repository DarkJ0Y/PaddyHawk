#!/usr/bin/env python3
"""
YOLO Detection with Custom Model using ncnn on Raspberry Pi 4
"""

import cv2
import ncnn
import numpy as np
import time
import os
import json

class CustomYOLODetector:
    def __init__(self, model_path="best_ncnn_model", conf_threshold=0.25, iou_threshold=0.45):
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        
        # Load ncnn model
        self.net = ncnn.Net()
        self.net.opt.use_vulkan_compute = False  # Disable Vulkan for Pi
        self.net.opt.num_threads = 4  # Use 4 cores
        
        # Load model files
        param_file = os.path.join(model_path, "model.param")
        bin_file = os.path.join(model_path, "model.bin")
        
        if not os.path.exists(param_file):
            print(f"ERROR: Model not found at {param_file}")
            print("Please convert your best.pt to ncnn format first:")
            print("  python -c \"from ultralytics import YOLO; YOLO('best.pt').export(format='ncnn')\"")
            raise FileNotFoundError(f"Model files not found in {model_path}")
        
        print(f"Loading model from {model_path}...")
        self.net.load_param(param_file)
        self.net.load_model(bin_file)
        print("Model loaded successfully!")
        
        # Try to load class names from data.yaml if exists
        self.class_names = self.load_class_names()
        
    def load_class_names(self):
        """Load class names from data.yaml if available"""
        try:
            import yaml
            if os.path.exists("data.yaml"):
                with open("data.yaml", 'r') as f:
                    data = yaml.safe_load(f)
                    if 'names' in data:
                        names = data['names']
                        if isinstance(names, list):
                            return {i: name for i, name in enumerate(names)}
                        elif isinstance(names, dict):
                            return names
        except:
            pass
        
        # Default class names (update these based on your model)
        print("Warning: data.yaml not found. Using generic class names.")
        return {
            0: 'class_0',
            1: 'class_1',
            # Add more classes as needed
        }
    
    def detect(self, frame):
        """Run detection on a frame"""
        # Get original dimensions
        orig_h, orig_w = frame.shape[:2]
        
        # Preprocess - resize to 320x320 (faster) or 640x640 (more accurate)
        input_size = 320  # Change to 640 for better accuracy but slower
        img = cv2.resize(frame, (input_size, input_size))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Create ncnn mat
        mat_in = ncnn.Mat.from_pixels(img, ncnn.Mat.PixelType.PIXEL_RGB, input_size, input_size)
        
        # Normalize (YOLO expects values between 0-1)
        mat_in.substract_mean_normalize([0, 0, 0], [1/255.0, 1/255.0, 1/255.0])
        
        # Run inference
        ex = self.net.create_extractor()
        ex.input("images", mat_in)
        
        # Get output
        ret, out = ex.extract("output")
        
        # Parse detections
        detections = []
        num_dets = out.h
        
        for i in range(num_dets):
            row = out.row(i)
            
            # Get bounding box (normalized coordinates)
            x1 = row[0] * orig_w
            y1 = row[1] * orig_h
            x2 = row[2] * orig_w
            y2 = row[3] * orig_h
            conf = row[4]
            cls = int(row[5])
            
            if conf > self.conf_threshold:
                detections.append({
                    'bbox': (int(x1), int(y1), int(x2), int(y2)),
                    'confidence': float(conf),
                    'class_id': cls,
                    'class_name': self.class_names.get(cls, f'class_{cls}')
                })
        
        # Apply NMS
        detections = self.nms(detections)
        
        # Draw results
        frame_out = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            label = f"{det['class_name']}: {det['confidence']:.2f}"
            
            # Draw bounding box
            cv2.rectangle(frame_out, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label background
            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame_out, (x1, y1 - label_h - 5), (x1 + label_w, y1), (0, 255, 0), -1)
            
            # Draw label text
            cv2.putText(frame_out, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        
        return frame_out, detections
    
    def nms(self, detections):
        """Non-maximum suppression"""
        if len(detections) == 0:
            return detections
        
        # Sort by confidence
        detections.sort(key=lambda x: x['confidence'], reverse=True)
        
        keep = []
        while detections:
            best = detections.pop(0)
            keep.append(best)
            
            detections = [d for d in detections if self.iou(best['bbox'], d['bbox']) < self.iou_threshold]
        
        return keep
    
    def iou(self, box1, box2):
        """Calculate IoU of two boxes"""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        inter_area = max(0, x2 - x1) * max(0, y2 - y1)
        box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
        box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union_area = box1_area + box2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0

def main():
    print("=" * 60)
    print("Custom YOLO Model Detection with ncnn on Raspberry Pi 4")
    print("=" * 60)
    
    # Configuration - UPDATE THESE PATHS
    MODEL_PATH = "best_ncnn_model"  # Folder containing model.param and model.bin
    CONF_THRESHOLD = 0.25
    
    # Check if model exists
    if not os.path.exists(MODEL_PATH):
        print(f"\nModel not found in '{MODEL_PATH}'")
        print("\nConverting your best.pt to ncnn format...")
        
        # Try conversion
        try:
            from ultralytics import YOLO
            print("Loading best.pt...")
            model = YOLO('/home/raspberrypi/best.pt')  # Update path if needed
            print("Exporting to ncnn...")
            model.export(format='ncnn', imgsz=320)
            print("Conversion complete!")
        except Exception as e:
            print(f"Conversion failed: {e}")
            print("\nPlease convert on another computer or check your best.pt path")
            return
    
    # Initialize detector
    try:
        detector = CustomYOLODetector(MODEL_PATH, conf_threshold=CONF_THRESHOLD)
    except Exception as e:
        print(f"Failed to load detector: {e}")
        return
    
    # Initialize camera
    print("\nOpening camera...")
    cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    if not cap.isOpened():
        print("Error: Cannot open camera")
        print("Try: sudo modprobe bcm2835-v4l2")
        return
    
    print("Camera ready!")
    print("\nControls:")
    print("  'q' - Quit")
    print("  's' - Save snapshot")
    print("  '+' - Increase confidence threshold")
    print("  '-' - Decrease confidence threshold")
    print(f"\nCurrent confidence threshold: {CONF_THRESHOLD}")
    print("Starting detection...\n")
    
    # FPS calculation
    fps = 0
    fps_counter = 0
    fps_time = time.time()
    conf_threshold = CONF_THRESHOLD
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break
        
        # Run detection
        start_time = time.time()
        frame_out, detections = detector.detect(frame)
        inference_time = (time.time() - start_time) * 1000
        
        # Calculate FPS
        fps_counter += 1
        if time.time() - fps_time >= 1.0:
            fps = fps_counter
            fps_counter = 0
            fps_time = time.time()
        
        # Display info
        cv2.putText(frame_out, f"FPS: {fps}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame_out, f"Inference: {inference_time:.1f}ms", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame_out, f"Objects: {len(detections)}", (10, 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame_out, f"Confidence: {conf_threshold:.2f}", (10, 120), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        cv2.putText(frame_out, "Custom Model - ncnn (RPi4)", (10, 145), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        
        # Show frame
        cv2.imshow("Custom YOLO Detection - Raspberry Pi 4", frame_out)
        
        # Handle keys
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"detection_{timestamp}.jpg"
            cv2.imwrite(filename, frame_out)
            print(f"Saved: {filename}")
        elif key == ord('+') or key == ord('='):
            conf_threshold = min(1.0, conf_threshold + 0.05)
            detector.conf_threshold = conf_threshold
            print(f"Confidence threshold: {conf_threshold:.2f}")
        elif key == ord('-') or key == ord('_'):
            conf_threshold = max(0.0, conf_threshold - 0.05)
            detector.conf_threshold = conf_threshold
            print(f"Confidence threshold: {conf_threshold:.2f}")
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("\nProgram terminated.")

if __name__ == "__main__":
    main()