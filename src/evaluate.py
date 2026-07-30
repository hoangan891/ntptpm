import os
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
from src.model import CatDogClassifier                          
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from torchvision import transforms
from sklearn.metrics import confusion_matrix
import logging
from tqdm import tqdm
from google.cloud import storage                                 

BALANCED_MODEL_PATH = "src/models/balanced_model_final.pth"
TEST_DIR = "data/test"
LOGS_DIR = "logs/evaluate"
LOG_FILE_PATH = os.path.join(LOGS_DIR, "evaluate.log")
BATCH_SIZE = 32
IMAGE_SIZE = (224, 224)

GCP_KEY_PATH = "gcp-key.json"
BUCKET_NAME = "dog-cat-project-results-bucket"

os.makedirs(LOGS_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(message)s",
    handlers=[logging.FileHandler(LOG_FILE_PATH, encoding="utf-8")]
)

def write_log(message):
    logging.info(message)

def print_screen(message):
    print(message)

def upload_to_gcs(local_file_path, destination_blob_name):
    if not os.path.exists(GCP_KEY_PATH):
        print_screen(f"[GCP WARNING] Không tìm thấy file khóa '{GCP_KEY_PATH}'. Bỏ qua bước đẩy lên Cloud.")
        return False
    try:
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = GCP_KEY_PATH
        client = storage.Client()
        bucket = client.bucket(BUCKET_NAME)
        blob = bucket.blob(destination_blob_name)
        
        blob.upload_from_filename(local_file_path)
        write_log(f"[GCP SUCCESS] Đã tải '{local_file_path}' lên GCS: gs://{BUCKET_NAME}/{destination_blob_name}")
        print_screen(f"[GCP UPLOAD] Hoàn tất đẩy '{destination_blob_name}' lên Google Cloud Storage!")
        return True
    except Exception as e:
        write_log(f"[GCP ERROR] Lỗi khi upload {local_file_path}: {str(e)}")
        print_screen(f"[GCP ERROR] Không thể tải lên Cloud: {str(e)}")
        return False

class TestDataset(Dataset):
    def __init__(self, test_dir):
        self.test_dir = test_dir
        self.image_paths = []
        self.labels = []
        self.transform = transforms.Compose([
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        for label, category in enumerate(["cat", "dog"]):
            category_dir = os.path.join(test_dir, category)
            if os.path.exists(category_dir):
                for img_name in os.listdir(category_dir):
                    if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                        self.image_paths.append(os.path.join(category_dir, img_name))
                        self.labels.append(label)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        img = self.transform(img)
        label = self.labels[idx]
        return img, label

def load_model():
    write_log("1. Tải mô hình Balanced...")
    print_screen("Đang tải mô hình...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    balanced_model = CatDogClassifier()
    if os.path.exists(BALANCED_MODEL_PATH):
        balanced_model.load_state_dict(torch.load(BALANCED_MODEL_PATH, map_location=device))
    else:
        raise FileNotFoundError(f"Không tìm thấy mô hình tại: {BALANCED_MODEL_PATH}")
    
    balanced_model.to(device)
    balanced_model.eval()
    
    write_log(f"Đã tải mô hình, chạy trên: {'GPU' if torch.cuda.is_available() else 'CPU'}")
    print_screen(f"Đã tải mô hình, chạy trên: {'GPU' if torch.cuda.is_available() else 'CPU'}")
    return balanced_model, device

def evaluate_model(model, device, test_loader, model_name="Balanced"):
    write_log(f"2. Đánh giá mô hình {model_name} trên tập test...")
    print_screen(f"Đang đánh giá mô hình {model_name}...")
    all_preds = []
    all_labels = []
    total, correct, cat_correct, cat_total, dog_correct, dog_total = 0, 0, 0, 0, 0, 0

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc=f"Đánh giá {model_name}", leave=False):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            total += labels.size(0)
            correct += (preds == labels).sum().item()
            
            cat_mask = (labels == 0)
            dog_mask = (labels == 1)
            cat_correct += (preds[cat_mask] == 0).sum().item()
            cat_total += cat_mask.sum().item()
            dog_correct += (preds[dog_mask] == 1).sum().item()
            dog_total += dog_mask.sum().item()

    accuracy = 100 * correct / total if total > 0 else 0
    cat_acc = 100 * cat_correct / cat_total if cat_total > 0 else 0
    dog_acc = 100 * dog_correct / dog_total if dog_total > 0 else 0
    
    write_log(f"{model_name} - Accuracy tổng quát: {accuracy:.2f}%")
    write_log(f"{model_name} - Cat Accuracy: {cat_acc:.2f}% (Đúng {cat_correct}/{cat_total})")
    write_log(f"{model_name} - Dog Accuracy: {dog_acc:.2f}% (Đúng {dog_correct}/{dog_total})")
    
    print_screen("\n" + "="*45)
    print_screen(f" KẾT QUẢ ĐÁNH GIÁ MÔ HÌNH ({model_name.upper()})")
    print_screen(f" Tổng số ảnh test: {total}")
    print_screen(f" Accuracy tổng quát: {accuracy:.2f}%")
    print_screen(f" Cat Acc: {cat_acc:.2f}% | Dog Acc: {dog_acc:.2f}%")
    print_screen("="*45 + "\n")
    
    return all_preds, all_labels, accuracy, cat_acc, dog_acc

def plot_confusion_matrix(preds, labels, model_name="Balanced"):
    write_log(f"3. Vẽ Confusion Matrix cho {model_name}...")
    print_screen(f"Đang vẽ Confusion Matrix cho {model_name}...")
    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Cat", "Dog"], yticklabels=["Cat", "Dog"])
    plt.xlabel("Dự đoán")
    plt.ylabel("Thực tế")
    plt.title(f"Confusion Matrix - {model_name}")
    
    file_path = os.path.join(LOGS_DIR, f"confusion_matrix_{model_name.lower()}.png")
    plt.savefig(file_path)
    plt.close()
    write_log(f"Đã lưu Confusion Matrix vào {file_path}")
    return file_path

def plot_accuracy_bar(accuracy, cat_acc, dog_acc, model_name="Balanced"):
    write_log(f"4. Vẽ Bar Chart cho Accuracy của {model_name}...")
    print_screen(f"Đang vẽ Bar Chart cho {model_name}...")
    plt.figure(figsize=(8, 6))
    categories = ["Tổng quát", "Cat", "Dog"]
    values = [accuracy, cat_acc, dog_acc]
    bars = plt.bar(categories, values, color=['#2b5c8f', '#6b3074', '#8c4227'])
    plt.ylim(0, 105)
    plt.ylabel("Accuracy (%)")
    plt.title(f"Accuracy - {model_name}")
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 1, f"{yval:.2f}%", ha='center', va='bottom')
        
    file_path = os.path.join(LOGS_DIR, f"accuracy_bar_chart_{model_name.lower()}.png")
    plt.savefig(file_path)
    plt.close()
    write_log(f"Đã lưu Bar Chart vào {file_path}")
    return file_path

if __name__ == "__main__":
    print_screen("Đang tải dữ liệu test...")
    test_dataset = TestDataset(TEST_DIR)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    write_log(f"Tổng số ảnh test: {len(test_dataset)}, Cat: {sum(1 for l in test_dataset.labels if l == 0)}, Dog: {sum(1 for l in test_dataset.labels if l == 1)}")
    print_screen(f"Tải xong: {len(test_dataset)} ảnh test")

    balanced_model, device = load_model()
    
    preds, labels, acc, cat_acc, dog_acc = evaluate_model(balanced_model, device, test_loader, "Balanced")

    cm_file = plot_confusion_matrix(preds, labels, "Balanced")
    bar_file = plot_accuracy_bar(acc, cat_acc, dog_acc, "Balanced")
    
    write_log("Đánh giá hoàn tất! Tiến hành đồng bộ lên Google Cloud Storage...")
    print_screen("\n--- ĐỒNG BỘ ĐẾN GOOGLE CLOUD STORAGE ---")
    
    upload_to_gcs(cm_file, "results/confusion_matrix_balanced.png")
    upload_to_gcs(bar_file, "results/accuracy_bar_chart_balanced.png")
    upload_to_gcs(BALANCED_MODEL_PATH, "models/balanced_model_final.pth")
    upload_to_gcs(LOG_FILE_PATH, "logs/evaluate.log")
    
    print_screen("==================================================")
    print_screen("ĐÁNH GIÁ VÀ ĐỒNG BỘ GOOGLE CLOUD HOÀN TẤT!")
    print_screen("==================================================")
