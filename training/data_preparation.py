# training/data_preparation.py

import os
import json
from tqdm import tqdm

def prepare_bdd100k_for_yolo():
    """
    This script converts the raw BDD100K dataset (with JSON labels) into the
    YOLOv8 `.txt` format required for training.

    NOTE: This is a computationally intensive process designed to be run once on a
    cloud platform (like Kaggle or Colab) with the dataset already attached.
    """
    print("Starting BDD100K data preparation process...")

    # --- Path Definitions ---
    # These paths assume a cloud environment where the dataset is pre-loaded.
    # On Kaggle, the input_dir would be '/kaggle/input/solesensei_bdd100k'.
    images_base_dir = "/path/to/bdd100k/images"  
    labels_base_dir = "/path/to/bdd100k/labels" 
    output_dir = "/path/to/yolo_dataset"         

    print(f"Output directory set to: {output_dir}")

    # --- Class Mapping ---
    class_mapping = {
        'car': 0, 'truck': 1, 'bus': 2, 'motorcycle': 3, 'bicycle': 4,
        'pedestrian': 5, 'traffic light': 6, 'traffic sign': 7, 'train': 8, 'rider': 9
    }

    # --- Directory Creation ---
    os.makedirs(os.path.join(output_dir, 'images/train'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'labels/train'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'images/val'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'labels/val'), exist_ok=True)

    # --- Conversion Function ---
    def convert_phase(phase):
        print(f"\nProcessing '{phase}' phase...")
        json_path = os.path.join(labels_base_dir, 'labels', f'bdd100k_labels_images_{phase}.json')
        
        with open(json_path) as f:
            labels_data = json.load(f)

        for item in tqdm(labels_data, desc=f"Converting {phase} labels"):
            image_name = item['name']
            image_path = os.path.join(images_base_dir, 'images', '100k', phase, image_name)
            
            if not os.path.exists(image_path):
                continue

            # Use symbolic links to save disk space in the cloud environment
            os.symlink(image_path, os.path.join(output_dir, 'images', phase, image_name))
            
            yolo_labels = []
            if 'labels' in item:
                for label in item['labels']:
                    category = label['category']
                    if category in class_mapping:
                        class_id = class_mapping[category]
                        box = label['box2d']
                        x1, y1, x2, y2 = box['x1'], box['y1'], box['x2'], box['y2']
                        
                        # BDD100K images are 1280x720
                        img_width, img_height = 1280, 720
                        
                        # Convert to YOLO format (normalized center_x, center_y, width, height)
                        center_x = (x1 + x2) / 2 / img_width
                        center_y = (y1 + y2) / 2 / img_height
                        width = (x2 - x1) / img_width
                        height = (y2 - y1) / img_height
                        
                        yolo_labels.append(f"{class_id} {center_x} {center_y} {width} {height}")

            label_filename = os.path.splitext(image_name)[0] + '.txt'
            with open(os.path.join(output_dir, 'labels', phase, label_filename), 'w') as f:
                f.write("\n".join(yolo_labels))

    # --- Run Conversion ---
    convert_phase('train')
    convert_phase('val')
    print("\nData preparation complete.")

if __name__ == "__main__":
    # This script is for documentation; it requires a specific cloud setup to run.
    print("This script documents the data preparation pipeline.")
    # prepare_bdd100k_for_yolo() # Uncomment to run