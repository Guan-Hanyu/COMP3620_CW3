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


# ---- 3. Model ----

# Padding 1 keeps the image size for a 3 x 3 kernel. The convolution needs no bias,
# because BatchNorm subtracts the mean straight afterwards.
def build_conv_unit(c_in, c_out):
    return nn.Sequential(nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
                         nn.BatchNorm2d(c_out),
                         nn.ReLU())


# The downsampling layer is the variable under study. Max pooling does not use c,
# but BlurPool blurs each channel separately and will need it.
def build_downsample(pool, c):
    if pool == 'max':
        return nn.MaxPool2d(kernel_size=2, stride=2)
    raise ValueError(f'unknown downsampling method: {pool!r}')


class PoolNet(nn.Module):
    def __init__(self, pool='max', width=64, n_blocks=3):
        super().__init__()
        layers = []
        c = 3   # RGB
        for i in range(n_blocks):
            c_out = width * 2**i
            layers.append(build_conv_unit(c, c_out))
            layers.append(build_conv_unit(c_out, c_out))
            layers.append(build_downsample(pool, c_out))
            c = c_out
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Linear(c, 10)

    # Global average pooling discards where a feature sits in the final map.
    def forward(self, x):
        x = self.features(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.classifier(x)


# Seed first: the initial weights are drawn when the model is created.
def build_model(pool='max', seed=0, width=64, n_blocks=3):
    set_random_seed(seed)
    model = PoolNet(pool, width, n_blocks)
    return model.to(DEVICE)

# ---- 4. Training and testing ----

# Evaluation mode makes BatchNorm use the running averages from training
# instead of the statistics of the current batch.
@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    n_correct, n_total = 0, 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        predicted = model(images).argmax(dim=1)
        n_correct += (predicted == labels).sum().item()
        n_total += len(labels)
    return n_correct / n_total


# evaluate switches the model to evaluation mode, so every epoch has to
# switch it back to training mode.
def train(model, train_loader, test_loader, lr=0.05, n_epochs=30):
    optimiser = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=n_epochs)
    history = {'train_loss': [], 'train_acc': [], 'test_acc': []}

    for epoch in range(n_epochs):
        model.train()
        total_loss, n_correct, n_total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            scores = model(images)
            loss = F.cross_entropy(scores, labels)

            optimiser.zero_grad()   # gradients accumulate otherwise
            loss.backward()
            optimiser.step()

            total_loss += loss.item() * len(labels)   # loss is the mean over the batch
            n_correct += (scores.argmax(dim=1) == labels).sum().item()
            n_total += len(labels)
        scheduler.step()

        history['train_loss'].append(total_loss / n_total)
        history['train_acc'].append(n_correct / n_total)
        history['test_acc'].append(evaluate(model, test_loader))
        print(f"epoch {epoch + 1}/{n_epochs}: loss {history['train_loss'][-1]:.3f}, "
              f"train accuracy {history['train_acc'][-1]:.3f}, test accuracy {history['test_acc'][-1]:.3f}")

    return history