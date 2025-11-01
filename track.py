import sys
from pathlib import Path
from ultralytics import YOLO

def main():
    """
    Main function to run the object tracking process on a user-specified video.
    """
    # --- Model and Path Configuration ---
    model_path = Path("models/yolov10m_bdd100k.pt")
    
    # --- User Input and Validation ---
    video_name = input("Enter the video file name (must be in the 'videos/' directory): ")
    video_path = Path(f"videos/{video_name}")

    if not model_path.is_file():
        print(f"Error: Model file not found at '{model_path}'.")
        sys.exit()

    if not video_path.is_file():
        print(f"Error: Video file not found at '{video_path}'. Please verify the file name and location.")
        sys.exit()

    # --- Object Tracking Execution ---
    try:
        print(f"\nInitializing model from: {model_path}")
        model = YOLO(model_path)

        print(f"Processing video: {video_path}")
        print("This may take a moment depending on the video length...")

        model.track(
            source=video_path,
            save=True,
            conf=0.40,
            tracker="botsort.yaml",
            project='.',
            name='tracking_output',
            exist_ok=True
        )
        
        print("\nProcess complete.")
        print(f"Output video saved to the 'tracking_output' directory.")

    except Exception as e:
        print(f"An unexpected error occurred during processing: {e}")

if __name__ == "__main__":
    main()