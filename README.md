# Face Mask Detector

This project detects face masks in real-time video streams using a two-stage approach:
1. Face detection using a Caffe-based SSD model.
2. Face mask classification using a fine-tuned MobileNetV2 model.

## Prerequisites

Before running the code, create a virtual environment and install the required dependencies.

```cmd
conda create --name env37 python=3.7
conda activate env37
pip install -r requirements.txt
```

## Training the Mask Detector

To train the mask detector model on the provided dataset, run the `train_mask.py` script. The script allows you to configure paths dynamically using command-line arguments.

```cmd
python train_mask.py --dataset dataset --plot report/plot.png --model mask_detector.model
```

### Arguments:
- `-d` / `--dataset`: Path to the input dataset (default: `dataset`).
- `-p` / `--plot`: Path to save the loss/accuracy plot (default: `report/plot.png`).
- `-m` / `--model`: Path to save the output trained model (default: `mask_detector.model`).

## Running the Face Mask Detector

After the model is trained, you can run the mask detection on your webcam video stream using `mask_video.py`.

```cmd
python mask_video.py --face face_detector --model mask_detector.model
```

### Arguments:
- `-f` / `--face`: Path to the directory containing the face detector model (default: `face_detector`).
- `-m` / `--model`: Path to the trained face mask detector model (default: `mask_detector.model`).
- `-c` / `--confidence`: Minimum probability threshold to filter weak face detections (default: `0.5`).

Press `q` during the video stream to exit.
