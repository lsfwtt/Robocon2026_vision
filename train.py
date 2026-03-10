from ultralytics import YOLO
from customized_trainer import CustomizedTrainer

def main():
    model = YOLO('yolo11s.pt')
    model.train(cfg='train.yaml', trainer=CustomizedTrainer)

if __name__ == "__main__":
    main()