"""
File: src/compare_models.py
Mục đích:
- So sánh hiệu suất giữa hai mô hình: imbalanced và balanced trên tập test (`data/test`).
- Tạo biểu đồ để trực quan hóa sự khác biệt về accuracy, confusion matrix, và quá trình huấn luyện (accuracy curves).

Các bước thực hiện:
1. Tải hai mô hình từ `src/models/imbalanced_model_final.pth` và `src/models/balanced_model_final.pth`.
2. Đánh giá cả hai mô hình trên tập test.
3. Vẽ biểu đồ so sánh:
   - Bar chart so sánh accuracy tổng quát, Cat, Dog.
   - Confusion matrix cho từng mô hình.
   - Accuracy curves giả định từ quá trình huấn luyện.
4. Lưu kết quả vào `logs/comparison`.
"""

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
import numpy as np

IMBALANCED_MODEL_PATH = "src/models/imbalanced_model_final.pth"
BALANCED_MODEL_PATH = "src/models/balanced_model_final.pth"
TEST_DIR = "data/test"
LOGS_DIR = "logs/comparison"
LOG_FILE_PATH = os.path.join(LOGS_DIR, "comparison.log")
BATCH_SIZE = 32
os.makedirs(LOGS_DIR, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s",
                    handlers=[logging.FileHandler(LOG_FILE_PATH, encoding="utf-8")])

def write_log(message):
    logging.info(message)

def print_screen(message):
    print(message)

class TestDataset(Dataset):
    def __init__(self, test_dir):
        self.test_dir = test_dir
        self.image_paths = []
        self.labels = []
        self.transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        for label, category in enumerate(["cat", "dog"]):
            category_dir = os.path.join(test_dir, category)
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

def load_model(model_path):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Không tìm thấy mô hình tại: {model_path}")
    model = CatDogClassifier()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model, device

def evaluate_model(model, device, test_loader):
    all_preds = []
    all_labels = []
    total, correct, cat_correct, cat_total, dog_correct, dog_total = 0, 0, 0, 0, 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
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
    accuracy = 100 * correct / total
    cat_acc = 100 * cat_correct / cat_total if cat_total > 0 else 0
    dog_acc = 100 * dog_correct / dog_total if dog_total > 0 else 0
    return all_preds, all_labels, accuracy, cat_acc, dog_acc

def plot_comparison(imbalanced_metrics, balanced_metrics, imbalanced_train_accs=None, balanced_train_accs=None):
    plt.figure(figsize=(10, 6))
    categories = ["Tổng quát", "Cat", "Dog"]
    imbalanced_values = [imbalanced_metrics[2], imbalanced_metrics[3], imbalanced_metrics[4]]
    balanced_values = [balanced_metrics[2], balanced_metrics[3], balanced_metrics[4]]
    x = range(len(categories))
    plt.bar([i - 0.2 for i in x], imbalanced_values, width=0.4, label="Imbalanced", color="orange")
    plt.bar([i + 0.2 for i in x], balanced_values, width=0.4, label="Balanced", color="blue")
    plt.xticks(x, categories)
    plt.ylabel("Accuracy (%)")
    plt.title("So sánh Accuracy giữa Imbalanced và Balanced trên tập Test")
    plt.legend()
    plt.savefig(os.path.join(LOGS_DIR, "accuracy_comparison.png"))
    plt.close()
    write_log("Đã lưu biểu đồ so sánh Accuracy vào logs/comparison/accuracy_comparison.png")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    sns.heatmap(confusion_matrix(imbalanced_metrics[1], imbalanced_metrics[0]), annot=True, fmt="d", cmap="Blues", 
                xticklabels=["Cat", "Dog"], yticklabels=["Cat", "Dog"], ax=ax1)
    ax1.set_title("Confusion Matrix (Imbalanced)")
    ax1.set_xlabel("Dự đoán")
    ax1.set_ylabel("Thực tế")
    sns.heatmap(confusion_matrix(balanced_metrics[1], balanced_metrics[0]), annot=True, fmt="d", cmap="Blues", 
                xticklabels=["Cat", "Dog"], yticklabels=["Cat", "Dog"], ax=ax2)
    ax2.set_title("Confusion Matrix (Balanced)")
    ax2.set_xlabel("Dự đoán")
    ax2.set_ylabel("Thực tế")
    plt.tight_layout()
    plt.savefig(os.path.join(LOGS_DIR, "confusion_matrix_comparison.png"))
    plt.close()
    write_log("Đã lưu biểu đồ so sánh Confusion Matrix vào logs/comparison/confusion_matrix_comparison.png")

    if imbalanced_train_accs is not None and balanced_train_accs is not None:
        plt.figure(figsize=(10, 6))
        epochs = range(1, len(imbalanced_train_accs) + 1)
        plt.plot(epochs, imbalanced_train_accs, label="Imbalanced", color="orange", marker='o')
        plt.plot(epochs, balanced_train_accs, label="Balanced", color="blue", marker='o')
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy (%)")
        plt.title("So sánh Accuracy trong quá trình huấn luyện")
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(LOGS_DIR, "training_accuracy_comparison.png"))
        plt.close()
        write_log("Đã lưu biểu đồ so sánh Accuracy huấn luyện vào logs/comparison/training_accuracy_comparison.png")
    else:
        write_log("Không có dữ liệu huấn luyện để vẽ Accuracy Curves.")

def extract_training_data(log_file):
    """Hàm giả định để trích xuất accuracy từ file log huấn luyện."""
    train_accs = []
    try:
        with open(log_file, 'r', encoding='utf-8') as f:
            for line in f:
                if "Final - Epoch" in line and "Train Acc" in line:
                    acc = float(line.split("Train Acc = ")[1].split("%")[0])
                    train_accs.append(acc)
        return train_accs
    except FileNotFoundError:
        write_log(f"Không tìm thấy file log: {log_file}")
        return None

if __name__ == "__main__":
    print_screen("Đang tải dữ liệu test...")
    test_dataset = TestDataset(TEST_DIR)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    write_log(f"Tổng số ảnh test: {len(test_dataset)}, Cat: {sum(1 for l in test_dataset.labels if l == 0)}, Dog: {sum(1 for l in test_dataset.labels if l == 1)}")
    print_screen(f"Tải xong: {len(test_dataset)} ảnh test")

    write_log("1. Tải và đánh giá mô hình Imbalanced...")
    try:
        imbalanced_model, device = load_model(IMBALANCED_MODEL_PATH)
        imbalanced_preds, imbalanced_labels, imbalanced_acc, imbalanced_cat_acc, imbalanced_dog_acc = evaluate_model(imbalanced_model, device, test_loader)
        write_log(f"Imbalanced - Accuracy: {imbalanced_acc:.2f}%, Cat Acc: {imbalanced_cat_acc:.2f}%, Dog Acc: {imbalanced_dog_acc:.2f}%")
        print_screen(f"Imbalanced: Accuracy = {imbalanced_acc:.2f}%, Cat Acc = {imbalanced_cat_acc:.2f}%, Dog Acc = {imbalanced_dog_acc:.2f}%")
    except FileNotFoundError as e:
        write_log(str(e))
        print_screen(str(e))
        exit(1)

    write_log("2. Tải và đánh giá mô hình Balanced...")
    try:
        balanced_model, device = load_model(BALANCED_MODEL_PATH)
        balanced_preds, balanced_labels, balanced_acc, balanced_cat_acc, balanced_dog_acc = evaluate_model(balanced_model, device, test_loader)
        write_log(f"Balanced - Accuracy: {balanced_acc:.2f}%, Cat Acc: {balanced_cat_acc:.2f}%, Dog Acc: {balanced_dog_acc:.2f}%")
        print_screen(f"Balanced: Accuracy = {balanced_acc:.2f}%, Cat Acc = {balanced_cat_acc:.2f}%, Dog Acc = {balanced_dog_acc:.2f}%")
    except FileNotFoundError as e:
        write_log(str(e))
        print_screen(str(e))
        exit(1)

    imbalanced_train_accs = extract_training_data("logs/imbalanced/train/train.log")
    balanced_train_accs = extract_training_data("logs/balanced/train/train.log")

    write_log("3. Vẽ biểu đồ so sánh...")
    plot_comparison(
        (imbalanced_preds, imbalanced_labels, imbalanced_acc, imbalanced_cat_acc, imbalanced_dog_acc),
        (balanced_preds, balanced_labels, balanced_acc, balanced_cat_acc, balanced_dog_acc),
        imbalanced_train_accs,
        balanced_train_accs
    )
    write_log("So sánh hoàn tất! Kết quả được lưu trong logs/comparison.")
    print_screen("So sánh hoàn tất! Kết quả đã lưu.")
