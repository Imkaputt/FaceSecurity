from ultralytics import YOLO

def main():
    model = YOLO("yolo11n.yaml") 
    results = model.train(
        data="dataset.yaml",  
        imgsz=640,            
        pretrained=False,     
        device="cpu"          
    )

if __name__ == "__main__":
    main()






    