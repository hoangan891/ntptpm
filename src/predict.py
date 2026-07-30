"""
File: src/predict.py
Mục đích:
- Dự đoán một ảnh cụ thể bằng cả hai mô hình (`balanced_model_final.pth` và `imbalanced_model_final.pth`).
- Ghép hai ảnh lại, mỗi bên hiển thị kết quả của một mô hình để so sánh.

Các bước thực hiện:
1. Tải cả hai mô hình từ `src/models/`.
2. Tải và xử lý ảnh đầu vào.
3. Dự đoán nhãn và xác suất từ cả hai mô hình.
4. Đánh giá đúng/sai nếu có nhãn thực tế.
5. Ghép hai ảnh: bên trái là Balanced, bên phải là Imbalanced, lưu vào `prediction_result_comparison.png`.
6. Lưu log vào `predict.log`.
"""

import os
import torch
import torch.nn as nn
from src.model import CatDogClassifier                          
from PIL import Image
import numpy as np
from torchvision import transforms
import matplotlib.pyplot as plt
import logging

BALANCED_MODEL_PATH = "src/models/balanced_model_final.pth"
IMBALANCED_MODEL_PATH = "src/models/imbalanced_model_final.pth"
LOGS_DIR = "logs/predict"
LOG_FILE_PATH = os.path.join(LOGS_DIR, "predict.log")
os.makedirs(LOGS_DIR, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s",
                    handlers=[logging.FileHandler(LOG_FILE_PATH, encoding="utf-8")])

def write_log(message):
    logging.info(message)

def print_screen(message):
    print(message)

def load_models():
    write_log("1. Tải cả hai mô hình...")
    print_screen("Đang tải cả hai mô hình...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    balanced_model = CatDogClassifier()
    if os.path.exists(BALANCED_MODEL_PATH):
        balanced_model.load_state_dict(torch.load(BALANCED_MODEL_PATH, map_location=device))
    else:
        raise FileNotFoundError(f"Không tìm thấy mô hình tại: {BALANCED_MODEL_PATH}")
    balanced_model.to(device)
    balanced_model.eval()
    
    imbalanced_model = CatDogClassifier()
    if os.path.exists(IMBALANCED_MODEL_PATH):
        imbalanced_model.load_state_dict(torch.load(IMBALANCED_MODEL_PATH, map_location=device))
    else:
        raise FileNotFoundError(f"Không tìm thấy mô hình tại: {IMBALANCED_MODEL_PATH}")
    imbalanced_model.to(device)
    imbalanced_model.eval()
    
    write_log(f"Đã tải cả hai mô hình, chạy trên: {'GPU' if torch.cuda.is_available() else 'CPU'}")
    print_screen(f"Đã tải cả hai mô hình, chạy trên: {'GPU' if torch.cuda.is_available() else 'CPU'}")
    return balanced_model, imbalanced_model, device

def load_image(image_path):
    write_log(f"2. Tải ảnh từ {image_path}...")
    print_screen(f"Đang tải ảnh từ {image_path}...")
    if not os.path.exists(image_path):
        error_msg = f"Không tìm thấy ảnh tại: {image_path}"
        print_screen(error_msg)
        write_log(error_msg)
        raise FileNotFoundError(error_msg)
    
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    img = Image.open(image_path).convert("RGB")
    img_tensor = transform(img).unsqueeze(0)
    write_log(f"Đã tải và xử lý ảnh thành tensor.")
    print_screen("Đã tải và xử lý ảnh.")
    return img, img_tensor

def predict(model, device, img_tensor, model_name):
    write_log(f"3. Dự đoán với mô hình {model_name}...")
    print_screen(f"Đang dự đoán với {model_name}...")
    img_tensor = img_tensor.to(device)
    with torch.no_grad():
        output = model(img_tensor)
        probabilities = nn.Softmax(dim=1)(output)
        pred = output.argmax(dim=1).item()
        pred_prob = probabilities[0][pred].item() * 100
        cat_prob = probabilities[0][0].item() * 100
        dog_prob = probabilities[0][1].item() * 100
    
    label = "Cat" if pred == 0 else "Dog"
    write_log(f"{model_name} - Dự đoán: {label} (ID: {pred}), Xác suất: {pred_prob:.2f}% (Cat: {cat_prob:.2f}%, Dog: {dog_prob:.2f}%)")
    return pred, label, pred_prob, cat_prob, dog_prob

def evaluate_prediction(pred, true_label=None):
    if true_label is None:
        return None
    true_label = true_label.lower()
    true_id = 0 if true_label == "cat" else 1 if true_label == "dog" else None
    if true_id is None:
        return None
    return pred == true_id

def plot_prediction(img, balanced_result, imbalanced_result, true_label=None):
    write_log("5. Ghép hai ảnh với kết quả dự đoán của từng mô hình...")
    print_screen("Đang ghép hai ảnh với kết quả dự đoán...")

    balanced_pred, balanced_label, balanced_prob, balanced_cat_prob, balanced_dog_prob = balanced_result
    imbalanced_pred, imbalanced_label, imbalanced_prob, imbalanced_cat_prob, imbalanced_dog_prob = imbalanced_result
    
    balanced_msg = f"Balanced: Dự đoán {balanced_label} ({balanced_prob:.2f}%)"
    imbalanced_msg = f"Imbalanced: Dự đoán {imbalanced_label} ({imbalanced_prob:.2f}%)"
    if true_label:
        balanced_correct = evaluate_prediction(balanced_pred, true_label)
        imbalanced_correct = evaluate_prediction(imbalanced_pred, true_label)
        balanced_msg += f", Kết quả: {'Đúng' if balanced_correct else 'Sai'} (Thực tế: {true_label})"
        imbalanced_msg += f", Kết quả: {'Đúng' if imbalanced_correct else 'Sai'} (Thực tế: {true_label})"
    print_screen(balanced_msg)
    print_screen(imbalanced_msg)

    img_array = np.array(img)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

    ax1.imshow(img_array)
    ax1.axis("off")
    balanced_title = f"Balanced\nDự đoán: {balanced_label} ({balanced_prob:.2f}%)\nCat: {balanced_cat_prob:.2f}%, Dog: {balanced_dog_prob:.2f}%"
    if true_label:
        balanced_title += f"\nKết quả: {'Đúng' if balanced_correct else 'Sai'} (Thực tế: {true_label})"
    ax1.set_title(balanced_title)

    ax2.imshow(img_array)
    ax2.axis("off")
    imbalanced_title = f"Imbalanced\nDự đoán: {imbalanced_label} ({imbalanced_prob:.2f}%)\nCat: {imbalanced_cat_prob:.2f}%, Dog: {imbalanced_dog_prob:.2f}%"
    if true_label:
        imbalanced_title += f"\nKết quả: {'Đúng' if imbalanced_correct else 'Sai'} (Thực tế: {true_label})"
    ax2.set_title(imbalanced_title)

    plt.tight_layout()
    plt.savefig(os.path.join(LOGS_DIR, "prediction_result_comparison.png"))
    plt.close()
    write_log("Đã lưu ảnh ghép vào logs/predict/prediction_result_comparison.png")
    print_screen("Đã lưu ảnh ghép.")

if __name__ == "__main__":
    IMAGE_PATH = "data/test/dog/dog.958.jpg"
    TRUE_LABEL = "dog"

    try:
        balanced_model, imbalanced_model, device = load_models()
        img, img_tensor = load_image(IMAGE_PATH)
        
        balanced_result = predict(balanced_model, device, img_tensor, "Balanced")
        imbalanced_result = predict(imbalanced_model, device, img_tensor, "Imbalanced")
        
        plot_prediction(img, balanced_result, imbalanced_result, TRUE_LABEL)
        
        write_log("Dự đoán hoàn tất! Kết quả được lưu trong logs/predict.")
        print_screen("Dự đoán hoàn tất! Kết quả đã lưu.")
    except FileNotFoundError as e:
        print_screen(str(e))
        exit(1)
    except Exception as e:
        print_screen(f"Đã xảy ra lỗi: {str(e)}")
        write_log(f"Đã xảy ra lỗi: {str(e)}")
        exit(1)
