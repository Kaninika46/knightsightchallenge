import json
import os
import shutil
from sklearn.model_selection import train_test_split

# PATHS BASED ON YOUR SCREENSHOT
BASE_RAW = "raw_data"
IMG_SOURCE = os.path.join(BASE_RAW, "images")
JSON_SOURCE = os.path.join(BASE_RAW, "labels")
DEST_DIR = "dataset"
IMG_W, IMG_H = 1280, 720 

def create_structure():
    for p in ['train/images', 'train/labels', 'val/images', 'val/labels']:
        os.makedirs(os.path.join(DEST_DIR, p), exist_ok=True)

def convert_to_yolo(json_path, output_txt_path):
    with open(json_path, 'r') as f:
        data = json.load(f)
    with open(output_txt_path, 'w') as f_out:
        for obj in data:
            x_c = (obj['x'] + obj['width'] / 2) / IMG_W
            y_c = (obj['y'] + obj['height'] / 2) / IMG_H
            w = obj['width'] / IMG_W
            h = obj['height'] / IMG_H
            f_out.write(f"0 {x_c} {y_c} {w} {h}\n")

# 1. Match images with labels
all_images = [f for f in os.listdir(IMG_SOURCE) if f.endswith(('.jpg', '.png', '.jpeg'))]
train_imgs, val_imgs = train_test_split(all_images, test_size=0.2, random_state=42)

create_structure()

# 2. Move and Convert
def process_set(img_list, set_name):
    print(f"Organizing {set_name} set...")
    for img_name in img_list:
        # Copy Image
        shutil.copy(os.path.join(IMG_SOURCE, img_name), 
                    os.path.join(DEST_DIR, set_name, 'images', img_name))
        
        # Find and Convert Matching JSON
        name_only = os.path.splitext(img_name)[0]
        json_path = os.path.join(JSON_SOURCE, name_only + ".json")
        
        if os.path.exists(json_path):
            txt_name = name_only + ".txt"
            convert_to_yolo(json_path, os.path.join(DEST_DIR, set_name, 'labels', txt_name))

process_set(train_imgs, 'train')
process_set(val_imgs, 'val')
print("Finished! Your 'dataset' folder is ready.")