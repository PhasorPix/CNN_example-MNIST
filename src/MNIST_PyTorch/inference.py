import time
import torch

from torch.utils.data import DataLoader

from src.MNIST_PyTorch.utilities import gpu_available, get_num_worker_threads
from src.MNIST_PyTorch.visualization import visualize_predictions


TEST_BATCH_SIZE = 512


def predict(logits):
    return torch.argmax(logits, dim=1)


def test_inference(model, test_set):
    workers = get_num_worker_threads()
    test_loader = DataLoader(test_set, shuffle=True, drop_last=False, batch_size=TEST_BATCH_SIZE, num_workers=workers)

    inference_start = time.time()
    test_accuracy(model, test_loader)
    print('Inference time: {:.2}s'.format(time.time() - inference_start))

    visualize_inference(model, test_loader)


def test_accuracy(model, test_loader):
    correct_predictions = 0
    with torch.no_grad():
        for test_batch_images, test_batch_values in test_loader:
            if gpu_available:
                test_batch_images = test_batch_images.cuda()
                test_batch_values = test_batch_values.cuda()

            logits = model(test_batch_images)
            prediction = predict(logits)
            correct_predictions += (prediction == test_batch_values).sum().item()

    prediction_accuracy = correct_predictions / len(test_loader.dataset)
    print('Model accuracy: {:.4}%'.format(prediction_accuracy * 100))


def visualize_inference(model, test_loader):
    test_iter = iter(test_loader)
    batch1_test_images, batch1_test_values = next(test_iter)
    example_test_images = batch1_test_images[:5]
    with torch.no_grad():
        if gpu_available:
            example_test_images = example_test_images.cuda()
            pass
        logits = model(example_test_images)
        prediction = predict(logits)
    visualize_predictions(example_test_images, prediction.tolist())
