# training/train_model.py

from ultralytics import YOLO

def train_all_weather_model():
    """
    This script documents the training process for the final all-weather model.
    
    NOTE: This training was performed on a cloud GPU (e.g., Google Colab or Kaggle)
    due to the high computational requirements.
    """
    
    # --- Model Configuration ---
    model_type = 'yolov10m.pt' # Using the medium-sized model for better accuracy
    
    # --- Dataset Configuration ---
    # This path points to the YAML file describing the prepared BDD100K dataset
    dataset_config_path = '/path/to/yolo_dataset/bdd_yolo.yaml' # Placeholder
    
    # --- Training Hyperparameters ---
    epochs = 50
    batch_size = 8
    image_size = 640
    
    print(f"Starting training with model: {model_type}")
    print(f"Dataset config: {dataset_config_path}")
    print(f"Training for {epochs} epochs.")
    
    # --- Load Model ---
    model = YOLO(model_type)
    
    # --- Execute Training ---
    # The actual training command that was run on the cloud GPU
    results = model.train(
        data=dataset_config_path,
        epochs=epochs,
        batch=batch_size,
        imgsz=image_size,
        device=0, # Use GPU
        project='/kaggle/working/runs', # Example output directory on cloud
        name='yolov10m_full_bdd100k_final'
    )
    
    print("\nTraining process complete.")
    print(f"Model and results saved to: {results.save_dir}")

if __name__ == "__main__":
    # This script is for documentation and is not intended to be run locally.
    print("This script documents the model training pipeline.")
    # train_all_weather_model() # Uncomment to run