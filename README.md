# Chest X-Ray Thoracic Pathology Classification Using Deep Learning

## Project Overview

This project focuses on classifying chest X-ray images into 20 different thoracic pathology classes.

Chest X-rays are commonly used to detect diseases and abnormalities affecting the lungs, heart, and surrounding thoracic structures. However, manually analyzing a large number of X-ray images can be difficult because some abnormalities are very subtle and different diseases can have similar visual patterns.

In this project, I used a Convolutional Neural Network (CNN) implemented using PyTorch to learn visual patterns from chest X-ray images and classify them into the given pathology classes.

## Problem Statement

The objective of the competition is to classify each chest X-ray image into one of 20 thoracic pathology classes, including the No Finding category.

The main challenges in this problem are class imbalance, subtle visual patterns and the high cost of false negative predictions.

A false negative is particularly important in medical diagnosis because missing an actual disease can be more serious than producing a false positive.

The competition therefore uses an asymmetric scoring system where:

True Positive = +1

False Positive = -1

False Negative = -5

The final score is macro-averaged so that different pathology classes receive equal importance.

## Dataset

The dataset contains chest X-ray images along with their corresponding pathology labels.

The training data contains the image identifiers and the associated labels for the 20 pathology classes. The test data contains images for which predictions need to be generated.

The final predictions are saved in the required submission.csv format.

## Approach

The project uses a CNN-based deep learning approach.

The overall workflow is:

Chest X-Ray Image

Image Preprocessing

Data Augmentation

CNN Feature Extraction

Fully Connected Layers

20 Class Prediction

Submission File

## Image Preprocessing

The images are resized to 128 x 128 pixels before being passed to the CNN.

For the training images, data augmentation is applied using:

Random horizontal flip

Random rotation

The purpose of augmentation is to provide more variation during training and help the model generalize better to unseen images.

## Train Validation Split

The training dataset is divided into two parts.

80 percent is used for training.

20 percent is used for validation.

The validation set is used to monitor the model performance during training.

## CNN Model

I implemented two CNN models in the notebook.

The first model is SimpleCNN and is used as a baseline model.

The second model is BetterCNN, which is an improved CNN architecture.

The improved model contains convolutional layers, batch normalization, ReLU activation, max pooling, adaptive average pooling and dropout.

The final fully connected layer produces predictions for the 20 classes.

## BetterCNN Architecture

The main structure of the improved CNN is:

Conv2D 3 to 32

Batch Normalization

ReLU

Max Pooling

Conv2D 32 to 64

Batch Normalization

ReLU

Max Pooling

Conv2D 64 to 128

Batch Normalization

ReLU

Max Pooling

Adaptive Average Pooling

Fully Connected Layer

Dropout

Final Fully Connected Layer

20 Class Output

## Training

The models are trained using PyTorch.

The main training settings used for the improved model are:

Optimizer: Adam

Initial Learning Rate: 0.0005

Loss Function: Cross Entropy Loss

Batch Size: 32

Number of Epochs: 6

Dropout: 0.4

Learning Rate Scheduler: StepLR

The learning rate scheduler reduces the learning rate during training to help the model converge more effectively.

## Validation

Training loss and validation loss are calculated after every epoch.

This helps to monitor the training process and understand how the model performs on unseen validation images.

## Submission

After training, the model is used to generate predictions for the test images.

The predicted results are converted into the required submission format and saved as:

submission.csv

This file can then be submitted to the competition.

## Technologies Used

Python

PyTorch

Torchvision

Pandas

NumPy

PIL

Matplotlib

Kaggle

## Repository Contents

chest_xray_classification.ipynb

README.md

The notebook contains the complete implementation including data loading, preprocessing, augmentation, CNN model development, training, validation and submission generation.

## Future Improvements

The current implementation can be improved further by treating the problem explicitly as a multi-label classification problem.

Possible improvements include using BCEWithLogitsLoss, class weighting, weighted sampling, focal loss and threshold optimization.

Transfer learning using models such as ResNet, DenseNet or EfficientNet could also be explored.

Grad-CAM could be added in the future to visualize the regions of the X-ray that influenced the model prediction.

## Disclaimer

This project is developed for educational and research purposes.

The model should not be used as a replacement for professional medical diagnosis.

## Conclusion

This project demonstrates how deep learning and CNNs can be applied to chest X-ray image classification.

The project starts with a baseline CNN and then improves the architecture using deeper convolutional layers, batch normalization, dropout, data augmentation, validation and learning rate scheduling.

The final pipeline generates predictions for the chest X-ray test images and creates the required submission.csv file.
