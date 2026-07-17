# Deep Learning for Waveform and Visual Pattern Recognition: From 2D MNIST to 1D ECG Arrhythmia Triage

This repository contains the complete implementation, visualization, and validation pipelines for two distinct convolutional neural network (CNN) architectures. The project bridges the mechanics of 2D spatial feature extraction (handwritten digit classification) with the clinical application of 1D temporal signal processing (automated cardiac arrhythmia detection).

## Project Overview

### Part I: MNIST Digit Classification (Baseline 2D Spatial CNN)
* **Dataset:** 60,000 training and 10,000 testing 28x28 grayscale images of handwritten digits (0–9).
* **Architecture:** 3-layer deep 2D-CNN with alternating 3x3 kernels and 2x2 max-pooling layers, terminating in a 128-neuron fully connected hidden layer.
* **Performance:** Achieved an evaluation accuracy of **99.54%** using stratified 5-fold cross-validation over 25 epochs.

### Part II: ECG Arrhythmia Detection (Clinical 1D Temporal CNN)
* **Dataset:** Patient-segmented MIT-BIH Arrhythmia Database (87,554 training rows, 21,892 test rows). 
* **Signal Structure:** Each sample consists of exactly 187 voltage data points sampled at **125 Hz**, capturing a total temporal window of **1,496 ms** (~1.5 seconds) per heartbeat.
* **Objective:** Binary classification distinguishing 'Normal' rhythms from active Arrhythmias under a highly unbalanced distribution (83% Normal vs. 17% Arrhythmia).
* **Core Architecture:** 4-layer 1D-CNN utilizing 5-element kernels, optimized specifically to capture the physical and physiological benchmarks of cardiac electrophysiology.

---

## 1D-CNN Temporal Receptive Field Physics

To design the 4-layer network intelligently, the kernel sizes were mapped mathematically to the physical time window visible to each layer at $125\text{ Hz}$ ($8.0\text{ ms}$ per sample):

| Stage | Input Length | Cumulative Stride ($S$) | Receptive Field ($R$) | Physical Time Window | Clinical / Physiological Signal Benchmark |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Input Signal** | 187 samples | 1 | 1 sample | $8.00\text{ ms}$ | Instantaneous voltage point |
| **Conv Layer 1** | 187 samples | 1 | 5 samples | **$40.00\text{ ms}$** | Local instantaneous slopes ($\frac{dV}{dt}$); triggers on sharp R-peaks |
| *Pool 1 ($s=2$)* | 93 samples | 2 | 5 samples | $40.00\text{ ms}$ | Spatial resolution reduction |
| **Conv Layer 2** | 93 samples | 2 | 13 samples | **$104.00\text{ ms}$** | Spans the typical duration of a human **QRS complex** ($70\text{--}100\text{ ms}$) |
| *Pool 2 ($s=2$)* | 46 samples | 4 | 13 samples | $104.00\text{ ms}$ | Spatial resolution reduction |
| **Conv Layer 3** | 46 samples | 4 | 29 samples | **$232.00\text{ ms}$** | Captures the entire QRS complex plus the adjacent PR/ST segments |
| *Pool 3 ($s=2$)* | 23 samples | 8 | 29 samples | $232.00\text{ ms}$ | Spatial resolution reduction |
| **Conv Layer 4** | 23 samples | 8 | 61 samples | **$488.00\text{ ms}$** | Spans nearly **half a second (~0.49s)**, providing broad macro-level context |

---

## Critical Optimization Strategies

### 1. Combating Class Imbalance via `pos_weight`
Due to the severe class imbalance in the patient dataset, a standard Binary Cross-Entropy (BCE) loss function risks converging to a lazy local minimum (predicting "Normal" for every patient). To prioritize clinical patient safety, the network utilizes `nn.BCEWithLogitsLoss(pos_weight=torch.tensor([10.0]))`. This configuration forces backpropagation to penalize missed arrhythmias **10 times harder** than false positives during training.

### 2. Post-Hoc Decision Boundary Shifting
The discriminative power of the feature extraction network is validated by an exceptional **ROC-AUC of 0.997**. To convert this strong feature extraction capability into maximum safety, the final decision boundary threshold was shifted down from $0.50$ to **$0.250$**. This adjustment successfully biased the network towards ultra-high sensitivity, achieving a final **Recall of 98.65%** and ensuring critical events are rarely missed.

### 3. Auditing the Overfitting Horizon
Auditing the validation loss curves across the 5-fold cross-validation folds revealed a clear overfitting horizon around **Epoch 8** (where validation loss reached a global minimum trough of $\approx 0.085$ before climbing to $0.132$ by Epoch 25). To maintain peak generalization, validation-loss checkpointing was implemented to freeze model weights at their optimal generalization state.

### 4. Edge-Ready Latency Performance
Evaluated across the entire 21,892 test dataset traces, the complete inference pipeline executed in a total of **0.21 seconds**. This evaluates to a per-heartbeat inference speed of **$< 10\ \mu\text{s}$ ($0.0096\text{ ms}$)**, making this 1D-CNN highly optimized for real-time edge processing on low-power, continuous medical wearables.

---

## Repository Structure

```text
├── MNIST_Training.ipynb        # Comprehensive notebook containing training and evaluations for 2D MNIST
├── model_definition.py         # PyTorch script hosting network classes (MNIST2D and Arrhythmia1D)
├── .gitignore                  # Prevents large data source files (*.csv) from overloading tracking
└── README.md                   # Technical documentation and theoretical background
