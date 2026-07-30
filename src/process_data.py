"""
File: src/process_data.py
Mục đích:
- Chuẩn bị dữ liệu thô từ thư mục `data/raw` để huấn luyện mô hình phân loại chó/mèo với dữ liệu không cân bằng (mèo = 3 lần chó).
- Tạo cấu trúc dữ liệu dễ sử dụng, cung cấp dữ liệu chung cho cả hai trường hợp imbalanced và balanced.

Các bước xử lý dữ liệu:
1. Xóa dữ liệu cũ trong thư mục `data/train` và `data/test`.
2. Chia dữ liệu từ `data/raw` thành tập train (70%) và test (30%), sao chép ảnh test vào thư mục.
3. Điều chỉnh tỷ lệ train sao cho số mèo = 3 lần số chó, sao chép ảnh train vào thư mục.
4. Xử lý ảnh (resize về 128x128, xóa ảnh lỗi) để chuẩn hóa đầu vào cho mô hình.
5. Tạo DataFrame chứa thông tin ảnh train (đường dẫn, nhãn) để quản lý dữ liệu.
6. Chia K-Fold (5 fold) trên tập train để dùng trong cross-validation.
7. Vẽ biểu đồ phân bố dữ liệu train để kiểm tra tính không cân bằng.
"""

import os
import shutil
import random
import logging
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm

RAW_PATH = "data/raw"
TRAIN_PATH = "data/train"
TEST_PATH = "data/test"
LOG_DIR = "logs/"
LOG_PATH = os.path.join(LOG_DIR, "process_data.log")
TRAIN_RATIO = 0.7
IMG_SIZE = (128, 128)
NUM_FOLDS = 5

os.makedirs(LOG_DIR, exist_ok=True)

logging.basicConfig(filename=LOG_PATH, level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s", encoding="utf-8")

def log_message(message):
    """Ghi thông điệp vào log và hiển thị trên màn hình."""
    logging.info(message)
    print(message)

def clear_old_data():
    log_message("\n1. Xóa dữ liệu cũ...")
    for path in [TRAIN_PATH, TEST_PATH]:
        if os.path.exists(path):
            shutil.rmtree(path)                  
        for category in ["cat", "dog"]:
            os.makedirs(os.path.join(path, category), exist_ok=True)                   
    log_message(f"==> Dữ liệu đã xóa. Dữ liệu mới sẽ được lưu tại: {TRAIN_PATH} và {TEST_PATH}")

def split_data():
    log_message("\n2. Chia train/test...")
    remaining_images = {"cat": [], "dog": []}                                         
    original_counts = {"cat": 0, "dog": 0}                      
    split_counts = {"train": {"cat": 0, "dog": 0}, "test": {"cat": 0, "dog": 0}}                           

    for category in ["cat", "dog"]:
        raw_dir = os.path.join(RAW_PATH, category)
        if not os.path.exists(raw_dir) or not os.listdir(raw_dir):
            raise ValueError(f"Thư mục {raw_dir} không tồn tại hoặc rỗng.")
        
        img_list = os.listdir(raw_dir)                     
        random.shuffle(img_list)                               
        total_images = len(img_list)
        train_size = int(total_images * TRAIN_RATIO)                           
        train_imgs = img_list[:train_size]                     
        test_imgs = img_list[train_size:]                        

        original_counts[category] = total_images
        split_counts["train"][category] = len(train_imgs)
        split_counts["test"][category] = len(test_imgs)
        remaining_images[category] = train_imgs                                     

        for img in test_imgs:
            src = os.path.join(raw_dir, img)
            dst = os.path.join(TEST_PATH, category, img)
            if os.path.exists(dst):
                raise FileExistsError(f"File {dst} đã tồn tại, kiểm tra trùng lặp tên file.")
            shutil.copy(src, dst)                     

    log_message(f"Raw: Dogs = {original_counts['dog']}, Cats = {original_counts['cat']}")
    log_message(f"Train (trước điều chỉnh): Dogs = {split_counts['train']['dog']}, Cats = {split_counts['train']['cat']}")
    log_message(f"Test: Dogs = {split_counts['test']['dog']}, Cats = {split_counts['test']['cat']}")
    return remaining_images

def adjust_train_ratio(remaining_images):
    log_message("\n3. Điều chỉnh tỷ lệ train (mèo = 3 lần chó)...")
    cat_images = remaining_images["cat"]                              
    dog_images = remaining_images["dog"]                              
    target_dogs = len(cat_images) // 3                                

    if len(dog_images) > target_dogs:
        dog_images = random.sample(dog_images, target_dogs)                                  

    for img in cat_images:
        src = os.path.join(RAW_PATH, "cat", img)
        dst = os.path.join(TRAIN_PATH, "cat", img)
        if os.path.exists(dst):
            raise FileExistsError(f"File {dst} đã tồn tại, kiểm tra trùng lặp tên file.")
        shutil.copy(src, dst)                    
    for img in dog_images:
        src = os.path.join(RAW_PATH, "dog", img)
        dst = os.path.join(TRAIN_PATH, "dog", img)
        if os.path.exists(dst):
            raise FileExistsError(f"File {dst} đã tồn tại, kiểm tra trùng lặp tên file.")
        shutil.copy(src, dst)                    

    adjusted_counts = {"cat": len(cat_images), "dog": len(dog_images)}
    log_message(f"Trước: Mèo = {len(remaining_images['cat'])}, Chó = {len(remaining_images['dog'])}")
    log_message(f"Sau: Mèo = {adjusted_counts['cat']}, Chó = {adjusted_counts['dog']}")
    return adjusted_counts

def preprocess_images():
    log_message("\n4. Xử lý ảnh...")
    total_processed, total_removed = 0, 0
    for subset in [TRAIN_PATH, TEST_PATH]:
        for category in ["cat", "dog"]:
            folder_path = os.path.join(subset, category)
            img_list = os.listdir(folder_path)
            for img_name in tqdm(img_list, desc=f"Xử lý {folder_path}"):
                img_path = os.path.join(folder_path, img_name)
                try:
                    img = Image.open(img_path).resize(IMG_SIZE)
                    img.save(img_path)
                    total_processed += 1
                except Exception as e:
                    os.remove(img_path)
                    total_removed += 1
                    logging.warning(f"Lỗi ảnh: {img_path} ({str(e)})")
    log_message(f"Ảnh resized: {total_processed}, ảnh lỗi xóa: {total_removed}")

def create_dataframe():
    log_message("\n5. Tạo DataFrame...")
    train_path = os.path.join(TRAIN_PATH)
    image_paths, labels = [], []
    valid_categories = {"cat": 0, "dog": 1}

    for category in os.listdir(train_path):
        if category not in valid_categories:
            continue
        label = valid_categories[category]
        category_path = os.path.join(train_path, category)
        for img_name in os.listdir(category_path):
            img_path = os.path.join(category_path, img_name)
            if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_paths.append(img_path)
                labels.append(label)

    if not image_paths:
        raise ValueError(f"Không có ảnh trong {train_path}.")

    df = pd.DataFrame({
        "id": range(1, len(image_paths) + 1),
        "image": [os.path.basename(p) for p in image_paths],
        "path": image_paths,
        "label": labels,
        "slabel": ['cat' if l == 0 else 'dog' for l in labels],
        "kfold": -1
    })
    log_message(f"Tổng ảnh train: {len(df)}")
    return df

def split_kfolds(df):
    log_message("\n6. Chia K-Fold...")
    skf = StratifiedKFold(n_splits=NUM_FOLDS, shuffle=True, random_state=42)
    for fold, (_, test_idx) in enumerate(skf.split(df, df["label"])):
        df.loc[test_idx, "kfold"] = fold
    csv_path = os.path.join("data", "train_data.csv")
    df.to_csv(csv_path, index=False)
    log_message(f"Đã lưu {csv_path} với {NUM_FOLDS} folds")

def plot_data_distribution(df):
    log_message("\n7. Vẽ biểu đồ phân bố...")
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x="slabel", hue="slabel", palette="viridis", legend=False)
    plt.title("Phân bố dữ liệu train (Không cân bằng)")
    plt.xlabel("Loại")
    plt.ylabel("Số lượng ảnh")
    plot_path = os.path.join("data", "data_distribution.png")
    plt.savefig(plot_path)
    plt.close()
    log_message(f"Đã lưu biểu đồ tại: {plot_path}")

def main():
    clear_old_data()
    remaining_images = split_data()
    adjust_train_ratio(remaining_images)
    preprocess_images()
    df = create_dataframe()
    split_kfolds(df)
    plot_data_distribution(df)
    log_message("\n==> XỬ LÝ HOÀN TẤT!")

if __name__ == "__main__":
    main()
