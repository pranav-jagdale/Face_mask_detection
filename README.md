# Face mask detection System
A real-time system that identifies whether a person is wearing a face mask using deep learning and computer vision. The application can detect multiple faces simultaneously and displays results through a web browser interface.

# Features:
>detects face masks in real time
>web-based interface using Flask
>Uses Mobile netv2 CNN for lightweight ,fast interface
>supports multiple faces in single frame
>Displays confidance score for each prediction

# Technologies:
>python
>Tensorflow/keras
>OPenCV
>Flask
>Numpy
>HTML/CSS

# Project structure:

mask_detection_system/
|
|-dataset/
|-mask_detector.keras
|-detect_mask_video
|-app.py
|templates/
|    |-index.html
|-requirements.txt
|-README.md    

# Installation:
1.
cd face-mask-detection

2.Create a virtual environment:
python -m venv maskenv
maskenv\Scripts\activate   # Windows

3.Install dependencies:
pip install -r requirements.txt

4.Training the Model

If you want to retrain the model with your dataset:

python train_mask_detector.py

5.Running Real-Time Detection

Run the detection using your webcam:

python detect_mask_video.py

6.Launching the Web Application

Start the Flask app:

python app.py

Open your browser at:

http://127.0.0.1:5000/

# How It Works

>The webcam captures live video frames.

>OpenCV detects faces in each frame.

>Each detected face is resized and normalized.

>The MobileNetV2 model predicts whether the face has a mask or not.

>Results are displayed with bounding boxes and confidence in real-time.

# Applications

>Hospitals and healthcare facilities.

>Airports, train stations, and public areas.

>Offices and educational institutions.

>Public safety monitoring during pandemics.
