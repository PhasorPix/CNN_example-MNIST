import time
import random

import torch
import torch.nn as torch_nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from MNIST_PyTorch.batch_sizes import BatchSizeManager
from MNIST_PyTorch.model_definition import ConvolutionalNetwork
from MNIST_PyTorch.inference import test_inference
from MNIST_PyTorch.utilities import gpu_available, get_num_worker_threads
from MNIST_PyTorch.visualization import visualize_loss


MNIST_IMAGE_FOLDER = './MNIST_images'
NUM_EPOCHS_GPU = 25
NUM_EPOCHS_CPU = 5
INITIAL_LEARNING_RATE = 0.0085
CPU_DATASET_REDUCTION = 4


def run_training_epoch(model, optimizer, loss_fn, training_loader):
    running_loss = 0.0
    for training_batch_images, training_batch_values in training_loader:
        if gpu_available:
            training_batch_images = training_batch_images.cuda()
            training_batch_values = training_batch_values.cuda()

        optimizer.zero_grad()
        logits = model(training_batch_images)
        loss = loss_fn(logits, training_batch_values)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    return running_loss / len(training_loader)


def get_training_data_loaders(training_set):
    workers = get_num_worker_threads()
    training_loaders = {
        batch_size: DataLoader(training_set, shuffle=True, drop_last=True, batch_size=batch_size, num_workers=workers)
            for batch_size in BatchSizeManager.BATCH_SIZES
    }

    return training_loaders


def run_full_training(model, training_set):
    loss_fn = torch_nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=INITIAL_LEARNING_RATE)

    # Reduce the learning rate every 5 epochs to track the batch size increases (so we're exploring
    # with noisier gradient estimates and larger steps at first, then we start using more
    # precise gradient estimates and taking smaller steps at the end to converge to the minimum loss)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.85)

    data_loaders = get_training_data_loaders(training_set)

    num_epochs = NUM_EPOCHS_GPU if gpu_available else NUM_EPOCHS_CPU

    epoch_losses = []
    for epoch in range(num_epochs):
        batch_size = BatchSizeManager.get_batch_size(epoch)
        data_loader = data_loaders[batch_size]

        running_loss = run_training_epoch(model, optimizer, loss_fn, data_loader)
        print('Running loss for epoch [{} / {}]: {:.4f}'.format(epoch + 1, num_epochs, running_loss))
        epoch_losses.append(min(running_loss, 1))

        scheduler.step()

    return epoch_losses


def main():
    normalize_transform = transforms.Normalize((.5,), (.5,))  # based on MNIST dataset properties
    transform = transforms.Compose([transforms.ToTensor(), normalize_transform])
    training_dataset = datasets.MNIST(root=MNIST_IMAGE_FOLDER, train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root=MNIST_IMAGE_FOLDER, train=False, download=True, transform=transform)

    if not gpu_available and len(training_dataset) > len(training_dataset) // CPU_DATASET_REDUCTION:
        subset_size = len(training_dataset) // CPU_DATASET_REDUCTION
        subset_indices = random.sample(range(len(training_dataset)), subset_size)
        training_dataset = Subset(training_dataset, subset_indices)

    MNIST_model = ConvolutionalNetwork()
    if gpu_available:
        MNIST_model.cuda()

    training_start = time.time()
    MNIST_model.train()  # Put the model in training mode
    losses = run_full_training(MNIST_model, training_dataset)
    print('\nTraining time: ' + str(round(time.time() - training_start)) + 's')
    
    visualize_loss(losses)

    MNIST_model.eval()  # Put the model in evaluation mode
    test_inference(MNIST_model, test_dataset)


if __name__ == '__main__':
    main()
