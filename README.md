# Dog Breed Image Classification (CNN, TensorFlow)

A convolutional neural network built from scratch in TensorFlow/Keras to classify images of five dog breeds: beagle, Bernese mountain dog, doberman, labrador retriever and Siberian husky.

This started as a Dataquest portfolio project, which I worked through to understand the full image classification pipeline: loading image data, building CNNs, controlling overfitting and evaluating predictions.

## What it does

- Loads images from folders with `image_dataset_from_directory`, using an 80/20 training and validation split, resized to 256×256 and batched.
- Trains three progressively better models and compares them.
- Evaluates the final model by comparing predicted and actual breeds on the validation set, alongside the images themselves.

## Approach and results

The interesting part of this project is watching overfitting appear and then come under control. All accuracies are on the validation set; random guessing on five classes gives 20%.

| Model | Training accuracy | Validation accuracy | Note |
|-------|------------------|--------------------|------|
| Basic CNN (single conv layer) | ~99% | ~29% | Severe overfitting: the model memorises the training set |
| Deeper CNN (3 conv blocks, max-pooling, dropout) | ~64% | ~33% | The gap narrows, but the model still overfits |
| Deeper CNN with data augmentation (flip, rotate, zoom) | ~56% | ~44% | Augmentation closes the gap and improves generalisation |

A model that scores 99% on training and 29% on validation has learned little that transfers, and augmentation is what improves performance on unseen images. On a small dataset like this, about 44% on five breeds from a CNN trained from scratch is a realistic result.

## How to run

Download the image folder from the dataset link below, place it next to the notebook as `images/` (one subfolder per breed), then run the notebook from top to bottom. A GPU is recommended for training.

## Dataset link

https://drive.google.com/uc?export=download&id=1sj62C-9WKD09-8iYSeEvXmAGQoY2oFFQ

## Tech stack

Python, TensorFlow/Keras, Pillow, pandas, NumPy.

## Notes

- Data augmentation (random flip, rotation and zoom) is applied only during training.
- Confusion between visually similar breeds is visible in the prediction table at the end of the notebook.
- A natural next step would be transfer learning from a pretrained network such as MobileNet or ResNet instead of training a small CNN from scratch.
