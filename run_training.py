#!/usr/bin/env python3
"""
Runner script for MNIST training.
This script ensures the proper Python path is set up before running the training module.
"""

import sys
import os

# Add the src directory to the Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

# Import and run the main function
from src.MNIST_PyTorch.training import main

if __name__ == '__main__':
    main() 