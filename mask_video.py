# import the necessary packages
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.models import load_model
from imutils.video import VideoStream
import numpy as np
import imutils
import time
import cv2
import os
import argparse

def detect_mask(frame, face_network, mask_network):
    # Retrieve the dimensions of the frame and create a blob from it
    (height, width) = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1.0, (224, 224), (104.0, 177.0, 123.0))

    # Feed the blob into the face detection network to acquire the detected objects.
    face_network.setInput(blob)
    detections = face_network.forward()
    print(detections.shape)

    # Create lists to store information about faces, 
	#including their positions and predictions made by the mask detection network.
    faces = []
    locations = []
    predictions = []

    # Loop through the detected entities.
    for i in range(0, detections.shape[2]):
        # Retrieve the confidence level (probability) linked to the detection.
        confidence = detections[0, 0, i, 2]

        # Filter out less certain detections by making sure the confidence level is higher 
	# than the specified minimum threshold.
        if confidence > args["confidence"]:
            # Compute the (x, y)-coordinates of the bounding box for the detected face
            box = detections[0, 0, i, 3:7] * np.array([width, height, width, height])
            (start_x, start_y, end_x, end_y) = box.astype("int")

            # Ensure the bounding box falls within the dimensions of the frame
            (start_x, start_y) = (max(0, start_x), max(0, start_y))
            (end_x, end_y) = (min(width - 1, end_x), min(height - 1, end_y))

            # Extract the face Region of Interest (ROI), convert it to RGB, resize to 224x224, and preprocess
            face_roi = frame[start_y:end_y, start_x:end_x]
            face_roi = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
            face_roi = cv2.resize(face_roi, (224, 224))
            face_roi = img_to_array(face_roi)
            face_roi = preprocess_input(face_roi)

            # Add the face and bounding box coordinates to their respective lists
            faces.append(face_roi)
            locations.append((start_x, start_y, end_x, end_y))

    # Make predictions only if at least one face was detected
    if len(faces) > 0:
        # For faster inference, batch predictions on all faces simultaneously
        faces = np.array(faces, dtype="float32")
        predictions = mask_network.predict(faces, batch_size=32)

    # Return a tuple containing the face locations and their corresponding predictions
    return (locations, predictions)

# Construct the argument parser and parse the arguments
ap = argparse.ArgumentParser()
ap.add_argument("-f", "--face", type=str,
	default="face_detector",
	help="path to face detector model directory")
ap.add_argument("-m", "--model", type=str,
	default="mask_detector.model",
	help="path to trained face mask detector model")
ap.add_argument("-c", "--confidence", type=float, default=0.5,
	help="minimum probability to filter weak detections")
args = vars(ap.parse_args())

# load our serialized face detector model from disk
print("[INFO] loading face detector model...")
prototxtPath = os.path.sep.join([args["face"], "deploy.prototxt"])
weightsPath = os.path.sep.join([args["face"],
	"res10_300x300_ssd_iter_140000.caffemodel"])
face_network = cv2.dnn.readNet(prototxtPath, weightsPath)

# load the face mask detector model from disk
print("[INFO] loading face mask detector model...")
mask_network = load_model(args["model"])

# initialize the video stream
print("[INFO] starting video stream...")
vs = VideoStream(src=0).start()

# loop over the frames from the video stream
while True:
	# grab the frame from the threaded video stream and resize it
	# to have a maximum width of 400 pixels
	frame = vs.read()
	frame = imutils.resize(frame, width=400)

	# detect faces in the frame and determine if they are wearing a
	# face mask or not
	(locs, preds) = detect_mask(frame, face_network, mask_network)

	# loop over the detected face locations and their corresponding
	# locations
	for (box, pred) in zip(locs, preds):
		# unpack the bounding box and predictions
		(startX, startY, endX, endY) = box
		(mask, withoutMask) = pred

		# determine the class label and color we'll use to draw
		# the bounding box and text
		label = "Mask" if mask > withoutMask else "No Mask"
		color = (0, 255, 0) if label == "Mask" else (0, 0, 255)

		# include the probability in the label
		label = "{}: {:.2f}%".format(label, max(mask, withoutMask) * 100)

		# display the label and bounding box rectangle on the output
		# frame
		cv2.putText(frame, label, (startX, startY - 10),
			cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
		cv2.rectangle(frame, (startX, startY), (endX, endY), color, 2)

	# show the output frame
	cv2.imshow("Frame", frame)
	key = cv2.waitKey(1) & 0xFF

	# if the `q` key was pressed, break from the loop
	if key == ord("q"):
		break

# do a bit of cleanup
cv2.destroyAllWindows()
vs.stop()