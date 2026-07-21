# Machine Learning Experiments

Collection of machine learning experiments covering classification and regression tasks using Scikit-Learn and TensorFlow/Keras.

Tasks with Z are parts of: https://github.com/przem85/podstawy_sztucznej_inteligencji/tree/main

## Z10_A_Perceptron.ipynb — Perceptron Classification

Explores the Perceptron algorithm for binary classification using synthetic `make_moons` data and the Iris dataset.  
Experiments include visualization of decision boundaries, effects of noise and dataset size, and evaluation using F1-score.

## Z10_B_keras.ipynb — Adult Income Classification

Uses a Keras neural network to predict whether a person's income exceeds $50K using the Adult Census dataset.  
The dataset is cleaned, encoded, and used to train a Dense neural network, comparing performance with and without feature normalization.

## Z10_C_FashionMNIST.ipynb — Fashion MNIST Classification

Classifies clothing images from the Fashion MNIST dataset using a fully connected neural network.  
The experiment includes data preprocessing, model training with Keras Dense layers, accuracy evaluation, and prediction visualization.

## Z10_D_MNIST.ipynb — MNIST Digit Classification

Uses a neural network to classify handwritten digits from the MNIST dataset.  
Images are normalized, labels are encoded, and the trained model is evaluated through accuracy metrics and prediction examples.

## Z10_E_Regression.ipynb — California Housing Price Prediction

Predicts housing prices using a neural network trained on the California Housing dataset.  
The model is trained for a regression task using mean squared error loss and evaluated on test data.

## catsVsDogs.ipynb - Dog vs Cat Classification with CNN

Classifies cat and dog images using a custom convolutional neural network implemented in PyTorch.
The experiment covers image preprocessing, dataset splitting, CNN training with Batch Normalization, and evaluation using accuracy and a normalized confusion matrix.

## cifar10.py - CIFAR-10 Image Classification with CNN

Classifies natural images from the CIFAR-10 dataset using a custom convolutional neural network implemented in PyTorch.
The experiment explores the impact of Batch Normalization, data augmentation, and training duration on model performance, with evaluation using classification accuracy and a normalized confusion matrix.

## cifar100.py - CIFAR-100 Image Classification with CNN

Classifies images from the CIFAR-100 dataset using a custom convolutional neural network implemented in PyTorch.
The experiment investigates the effects of different optimizers, learning rates, batch sizes, and network architectures on performance, highlighting the increased difficulty of fine-grained image classification compared to CIFAR-10. Model performance is evaluated using classification accuracy and a normalized confusion matrix.


## cifar100resnet_1.py - CIFAR-100 Classification with Transfer Learning (ResNet-18)

Applies transfer learning using a pretrained ResNet-18 model to classify images from the CIFAR-100 dataset.
The experiment compares three fine-tuning strategies—training the entire network, fine-tuning only the later layers, and training only the final classification layer—to evaluate the impact of different transfer learning approaches. Performance is measured using classification accuracy and a normalized confusion matrix.

## CNN.py -> MNIST Digit Classification with Convolutional Neural Network

Classifies handwritten digits from the MNIST dataset using a custom convolutional neural network implemented in PyTorch.
The experiment demonstrates the transition from fully connected networks to CNNs by introducing convolutional and max-pooling layers for automatic feature extraction. Model performance is evaluated using classification accuracy and both standard and normalized confusion matrices.

## digits_sequential_test2.py - MNIST Architecture Experiments with Multilayer Perceptrons

Investigates how multilayer perceptron architecture affects handwritten digit classification on the MNIST dataset.
The experiment compares different network depths, training durations, and the use of Dropout regularization to analyze their impact on classification accuracy and model generalization.

## fashion_cnn.py - Fashion MNIST Classification with CNN

Classifies clothing images from the Fashion MNIST dataset using a custom convolutional neural network implemented in PyTorch.
The experiment investigates the effects of network depth, Batch Normalization, and data augmentation on image classification performance. Model quality is evaluated using classification accuracy and a normalized confusion matrix.

## feature_maps.py - CNN Feature Map Visualization

Visualizes feature maps produced by the convolutional layers of a custom CNN trained on the MNIST dataset.
The experiment demonstrates how different convolutional filters respond to handwritten digits, providing insight into the hierarchical feature extraction process inside convolutional neural networks.

## mnist.py - MNIST Digit Classification with Multilayer Perceptron

Classifies handwritten digits from the MNIST dataset using a simple multilayer perceptron implemented in PyTorch.
The experiment introduces the complete neural network training pipeline, including data loading, optimization with backpropagation, model evaluation, and prediction on unseen images.

## SVHN.py - SVHN Digit Classification with CNN

Classifies real-world digit images from the Street View House Numbers (SVHN) dataset using a custom convolutional neural network implemented in PyTorch.
The experiment applies convolutional feature extraction, Batch Normalization, and image preprocessing techniques to handle more complex RGB images compared to MNIST. Model performance is evaluated using classification accuracy and a normalized confusion matrix.

## SVHN_resnet.py - SVHN Classification with ResNet Transfer Learning

Uses transfer learning with a pretrained ResNet-18 model to classify digit images from the SVHN dataset.
The experiment replaces the original classifier with a custom output layer and fine-tunes the pretrained network on a real-world image classification task. Data augmentation and image preprocessing techniques are applied, with performance evaluated using classification accuracy and a normalized confusion matrix.

## Dataset Setup

Some experiments use external datasets that are not included in this repository due to size limitations.

Before running these experiments, download the required dataset manually and update the dataset path inside the code to match the location on your machine.
