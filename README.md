# Robust Automotive Perception System

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Status](https://img.shields.io/badge/Status-In_Development-blue.svg)](https://github.com/subhadip56/robust-automotive-perception-system)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A real-time perception pipeline for automotive applications, designed to enhance driver awareness and safety. This system detects and tracks critical road actors across diverse environmental conditions.

**This project is currently under active development for the Shell-Edunet-AICTE Internship Program.**

---

## 1. Project Objective

The primary goal of this project is to engineer a robust, end-to-end computer vision system capable of real-time object detection and tracking in automotive environments. A key focus is to overcome the "domain gap" challenge, where models trained on ideal data fail in adverse conditions such as nighttime or poor weather. The system is being developed to provide reliable perception as a foundational component for Advanced Driver-Assistance Systems (ADAS).

---

## 2. Current Progress & Milestones

This repository reflects the successful completion of the initial development phases. Key accomplishments to date include:

* **Successful Model Training:** A powerful **YOLOv10m** model has been fine-tuned on the comprehensive **Berkeley DeepDrive (BDD100K) dataset**. This provides a strong, all-weather foundation for the system.
* **Tracking Implementation:** The **BoT-SORT** algorithm has been integrated to provide robust, persistent tracking of detected objects.
* **Interactive Demo:** A functional web application has been built using **Streamlit** to demonstrate the system's capabilities on user-uploaded videos.
* **End-to-End Pipeline:** A complete pipeline has been established, from data preparation and model training in the cloud to local deployment and application development.

---

## 3. Target Capabilities

The system is being trained and optimized to detect and track the most critical road actors relevant to driver safety. Based on the BDD100K dataset, the model's target classes are:

- **Vehicles:** `car`, `truck`, `bus`
- **Vulnerable Road Users:** `pedestrian`, `bicycle`, `motorcycle`
- **Infrastructure:** `traffic light`, `traffic sign`

---

## 4. Technical Stack

| Component            | Technology/Library           |
|----------------------|------------------------------|
| **Core Framework** | PyTorch                      |
| **Detection Model** | YOLOv10m (fine-tuned)        |
| **Training Dataset** | BDD100K (Berkeley DeepDrive) |
| **Tracking Algorithm** | BoT-SORT                     |
| **Interactive Demo** | Streamlit                    |
| **Core Libraries** | Ultralytics, OpenCV, NumPy   |

---

## 5. Setup and Installation

These instructions are for setting up the current version of the project on a local macOS or Linux-based system.

### Prerequisites
- Conda package manager
- Python 3.10+

### Installation Steps

1.  **Clone the Repository:**
    ```bash
    git clone https://github.com/subhadip56/robust-automotive-perception-system.git
    cd robust-automotive-perception-system
    ```
2.  **Create and Activate Conda Environment:**
    ```bash
    conda create --name adas_project python=3.10 -y
    conda activate adas_project
    ```

3.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Download the Trained Model:**
    Download the current trained model (`yolov10m_bdd100k.pt`) and place it in a new `models/` directory within the project folder. **(Note: A public link for the model will be provided upon project completion).**

---

## 6. Usage

### Command-Line Interface
Place your test videos in a `videos/` directory.

-   **To run detection and tracking:**
    ```bash
    python track.py
    ```
    The script will prompt you for a video filename.

-   **To run detection only:**
    ```bash
    python inference.py
    ```

### Interactive Web Application
Launch the Streamlit web application for a user-friendly interface.

```bash
streamlit run app.py