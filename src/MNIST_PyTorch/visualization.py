import math

import matplotlib
matplotlib.use('TkAgg')
from matplotlib import pyplot as plt


def visualize_predictions(images, labels):
    subplots_x = int(math.ceil(len(images) / 5))
    plt.figure(figsize=(10,2*subplots_x))
    for i in range(min(len(images), subplots_x*5)):
        plt.subplot(subplots_x,5,i+1)
        plt.xticks([])
        plt.yticks([])
        plt.grid(False)
        numpy_image = images[i].squeeze().cpu().numpy()
        plt.imshow(numpy_image, cmap=plt.cm.binary)
        plt.xlabel('Prediction: ' + str(labels[i]))
    plt.show()


def visualize_loss(losses):
    _, axes = plt.subplots(figsize=(5, 5))
    axes.plot(range(1, len(losses) + 1), losses, label='Training Loss')
    axes.set_xlabel('Epoch')
    axes.set_ylabel('Loss')
    axes.set_title('Training loss')
    plt.show()
