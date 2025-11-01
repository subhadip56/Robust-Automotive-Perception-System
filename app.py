import streamlit as st
from ultralytics import YOLO
from pathlib import Path
import tempfile
import shutil  

st.set_page_config(layout="wide")

st.title("Robust Automotive Perception System 🚗")
st.write("Upload a video to detect and track objects using a fine-tuned YOLOv10m model.")

# --- MODEL LOADING ---
@st.cache_resource
def load_model():
    model_path = Path("models/yolov10m_bdd100k.pt")
    if not model_path.is_file():
        st.error(f"Model file not found at '{model_path}'. Please ensure the model is in the correct directory.")
        return None
    return YOLO(model_path)

model = load_model()

# --- FILE UPLOADER ---
uploaded_file = st.file_uploader("Choose a video file", type=["mp4", "mov", "avi"])

if model and uploaded_file is not None:
    # Save the uploaded video to a temporary file
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
    tfile.write(uploaded_file.read())
    video_path = Path(tfile.name)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Original Video")
        st.video(str(video_path))

    with col2:
        st.subheader("Object Tracking Results")
        
        if st.button("Start Processing"):
            with st.spinner("Analyzing video... This may take a moment. ⏳"):
                
                output_dir = Path("streamlit_output")
                
                # --- THIS IS THE CRITICAL FIX ---
                # Define the path to the specific results folder for this run
                results_dir = output_dir / "track_results"
                # If the folder already exists from a previous run, delete it completely
                if results_dir.exists():
                    shutil.rmtree(results_dir)
                # --------------------------------

                # --- Run Tracking ---
                model.track(
                    source=str(video_path), 
                    save=True, 
                    conf=0.40, 
                    project=str(output_dir), 
                    name="track_results"
                    # exist_ok is no longer needed as we are ensuring a clean directory
                )
                
                # --- Display Results ---
                # Now we can be sure there is only one video in the folder
                processed_video_path = list(results_dir.glob("*.mp4"))
                if processed_video_path:
                    st.video(str(processed_video_path[0]))
                    st.success("Analysis complete.")
                else:
                    st.error("Processing failed or no video was generated.")
            
            # Clean up the temporary file
            video_path.unlink()