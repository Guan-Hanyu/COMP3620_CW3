import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# ---- 1. Device and random seed ----

if torch.cuda.is_available():
    DEVICE = torch.device('cuda')
elif torch.backends.mps.is_available():
    DEVICE = torch.device('mps')   # Apple silicon
else:
    DEVICE = torch.device('cpu')


# Python, NumPy and PyTorch each keep their own random number generator,
# so all three need seeding. torch.manual_seed also seeds the GPU.
def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---- 2. Data ----

# Per-channel mean and standard deviation of the CIFAR-10 training set
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


# Random shift: pad by max_shift pixels, then crop back to 32 x 32.
# The crop works on PIL images, so it has to come before ToTensor.
def build_train_transform(augment, max_shift):
    steps = []
    if augment:
        steps.append(transforms.RandomCrop(32, padding=max_shift))
    steps.append(transforms.ToTensor())
    steps.append(transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD))
    return transforms.Compose(steps)


def build_test_transform():
    return transforms.Compose([transforms.ToTensor(),
                               transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)])


# The shuffling order gets its own generator, so it can be seeded
# separately from the weight initialisation.
def get_loaders(augment=False, max_shift=4, seed=0, batch_size=128):
    train_set = datasets.CIFAR10(root='data', train=True, download=True,
                                 transform=build_train_transform(augment, max_shift))
    test_set = datasets.CIFAR10(root='data', train=False, download=True,
                                transform=build_test_transform())

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, generator=generator)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader