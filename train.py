from ultralytics import YOLO
import os
import glob

def main():
    # 1. Automatically find the LATEST training folder inside 'runs/detect'
    search_path = os.path.join('runs', 'detect', 'train*', 'weights', 'last.pt')
    checkpoints = glob.glob(search_path)
    
    if not checkpoints:
        print("❌ No 'last.pt' found. Starting fresh training instead...")
        model = YOLO('yolov8n.pt') 
        model.train(
            data='data.yaml',
            epochs=50,
            batch=16,
            workers=2,
            device=0
        )
    else:
        # Sort by time to get the absolute newest checkpoint
        latest_checkpoint = max(checkpoints, key=os.path.getmtime)
        print(f"✅ Found latest checkpoint: {latest_checkpoint}")
        print("🚀 Resuming training...")
        
        model = YOLO(latest_checkpoint)
        model.train(
            resume=True,
            batch=16,
            workers=2,
            device=0
        )

if __name__ == '__main__':
    main()