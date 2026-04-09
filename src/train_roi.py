from ultralytics import YOLO

def train():
    # Load pretrained YOLOv8 model
    model = YOLO("yolov8m.pt")

    # Train model on your dataset
    model.train(
        data="dataset/data.yaml",  # dataset config
        epochs=50,                 # increase to 100 later if needed
        imgsz=640,                 # image size
        batch=8,                   # adjust if GPU memory issue
        device=0,                  # use GPU (RTX 5060)
        workers=4,                 # speed up data loading
        verbose=True               # show logs
    )

if __name__ == "__main__":
    train()