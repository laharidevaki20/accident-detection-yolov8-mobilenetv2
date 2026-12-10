# 🚗 Accident Detection from CCTV Images (YOLOv8 + MobileNetV2)

A hybrid deep learning project that detects vehicles in a road image with **YOLOv8** and classifies the scene as **Accident** or **No Accident** with a **MobileNetV2** CNN.

## Demo
![Result](result_top.png)
![Verdict](result_verdict.png)

## How it works
1. **YOLOv8n** detects objects (vehicles, people) in the image.
2. Each detected region is cropped.
3. **MobileNetV2** classifies each crop as Accident or No Accident.
4. The final verdict is shown on the annotated image.

## Results
- Test accuracy: **93%** on 100 test images
- Accident: precision 0.95, recall 0.89, F1 0.92
- No Accident: precision 0.91, recall 0.96, F1 0.94

## Dataset
[Accident Detection from CCTV Footage](https://www.kaggle.com/datasets/ckay16/accident-detection-from-cctv-footage) (Kaggle). Images resized to 256x256. 791 training images.

## Tech stack
Python, TensorFlow/Keras, Ultralytics YOLOv8, OpenCV, NumPy, Matplotlib, Gradio, Google Colab (T4 GPU)

## Files
- Jupyter notebook (`.ipynb`) - full code: data loading, training, YOLO + CNN hybrid detection, Gradio app
- `accident_mobilenetv2 (2).keras` - trained MobileNetV2 model
- `result_top.png`, `result_verdict.png` - demo screenshots

## How to run
1. Open the notebook in Google Colab and select a GPU runtime (T4).
2. Run the cells from top to bottom.
3. The dataset downloads automatically from Kaggle.

## Limitations and future work
- Works on single images, not live video yet.
- Confidence drops on blurry, dark or cluttered scenes.
- Future: real-time video detection, more training data, data augmentation.

## Team
Final-year B.Tech project (team of 4), Mohan Babu University.
