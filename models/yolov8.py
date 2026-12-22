from ultralytics import YOLO

# Load model YOLOv8n
# model = YOLO('yolov8n.pt')

# Thiết lập các tùy chọn cho quá trình training
# train_args = {
#     'data': '../data/data.yaml',  # Đường dẫn đến file cấu hình dataset
#     'epochs': 100,  # Số lượng epochs để train
#     'batch': 16,  # Kích thước batch
#     'imgsz': 640,  # Kích thước hình ảnh đầu vào
#     'name': 'license_plate_detection',  # Tên của mô hình
#     'exist_ok': True,  # Cho phép ghi đè nếu mô hình đã tồn tại
# }

# Bắt đầu quá trình training
# results = model.train(**train_args)

# Sau khi training, bạn có thể đánh giá mô hình trên tập test
# results = model.val()  # Đánh giá mô hình trên tập validation

# Lưu mô hình đã train
# model.save('license_plate_detection.pt')

# print('Training completed. Model saved as license_plate_detection.pt')

class YOLOv8n:
    def __init__(self, model_path = './best.pt'):
        self.model = YOLO(model_path)
    
    def predict(self, image, verbose=False):
        # predict the image
        results = self.model(image, verbose=verbose)
        return results
    
    def train(self, data_yaml_path, epochs, batch_size, img_size, model_name):
        train_args = {
            'data': data_yaml_path,
            'epochs': epochs,
            'batch': batch_size,
            'imgsz': img_size,
            'name': model_name,
        }
        self.model.train(**train_args)
        self.model.save(f'{model_name}.pt')
    
    def evaluate(self, data_path):
        results = self.model.val(data = data_path)
        return results
