import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


# ---- 1. Device and random seed ----

if torch.cuda.is_available():
    DEVICE = torch.device('cuda')
elif getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available():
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

    train_set = datasets.CIFAR10(
        root='data',
        train=True,
        download=True,
        transform=build_train_transform(augment, max_shift)
    )

    val_set = datasets.CIFAR10(
        root='data',
        train=True,
        download=True,
        transform=build_test_transform()
    )

    test_set = datasets.CIFAR10(
        root='data',
        train=False,
        download=True,
        transform=build_test_transform()
    )

    # Fixed split for fair comparison across experiments
    split_generator = torch.Generator().manual_seed(42)
    indices = torch.randperm(50000, generator=split_generator).tolist()

    train_indices = indices[:45000]
    val_indices = indices[45000:]

    train_subset = Subset(train_set, train_indices)
    val_subset = Subset(val_set, val_indices)

    generator = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False
    )

    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, val_loader, test_loader


# ---- 3. Model ----

# Padding 1 keeps the image size for a 3 x 3 kernel. The convolution needs no bias,
# because BatchNorm subtracts the mean straight afterwards.
def build_conv_unit(c_in, c_out):
    return nn.Sequential(nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
                         nn.BatchNorm2d(c_out),
                         nn.ReLU())


class BlurPool(nn.Module):
    """Fixed, channel-wise low-pass filtering followed by stride-2 sampling.

    The 3 x 3 kernel is the outer product of [1, 2, 1] / 4 with itself.
    Reflection padding keeps constant feature maps constant at their borders.
    This layer does not include the dense maximum operation; build_downsample
    composes the two operations for the anti-aliased max-pooling condition.
    """

    def __init__(self, channels):
        super().__init__()
        if isinstance(channels, bool) or not isinstance(channels, int) or channels < 1:
            raise ValueError('channels must be a positive integer')
        self.channels = channels
        kernel = torch.tensor([[1., 2., 1.],
                               [2., 4., 2.],
                               [1., 2., 1.]]) / 16
        # A buffer follows .to(device/dtype) and is saved in checkpoints,
        # but is not a parameter that the optimiser can update.
        self.register_buffer('kernel', kernel[None, None].repeat(channels, 1, 1, 1))

    def forward(self, images):
        if images.ndim != 4 or images.shape[1] != self.channels:
            raise ValueError(f'expected NCHW input with {self.channels} channels')
        if not images.is_floating_point():
            raise TypeError('BlurPool expects floating-point features')
        if min(images.shape[-2:]) < 2:
            raise ValueError('reflection padding requires height and width of at least 2')
        padded = F.pad(images, (1, 1, 1, 1), mode='reflect')
        return F.conv2d(padded, self.kernel, stride=2, groups=self.channels)

    def extra_repr(self):
        return f'channels={self.channels}, filter_size=3, stride=2, padding=reflect'


# Keep the dense maximum in both conditions. Only the blur branch inserts a
# low-pass filter before decimation, as in Zhang (2019), Section 3.2.
def build_downsample(pool, c):
    if pool == 'max':
        return nn.MaxPool2d(kernel_size=2, stride=2)
    if pool == 'blur':
        return nn.Sequential(nn.MaxPool2d(kernel_size=2, stride=1), BlurPool(c))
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
def train(model, train_loader, val_loader, lr=0.05, n_epochs=30):
    optimiser = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=n_epochs)
    history = {'train_loss': [], 'train_acc': [], 'val_acc': []}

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
        history['val_acc'].append(evaluate(model, val_loader))
        print(f"epoch {epoch + 1}/{n_epochs}: loss {history['train_loss'][-1]:.3f}, "
            f"train accuracy {history['train_acc'][-1]:.3f}, val accuracy {history['val_acc'][-1]:.3f}")

    return history

# ---- 5. Shift consistency ----

# Pad by p pixels, then crop a window back to the original size. The centre
# window starts at (p, p); moving it left by dx shows the content shifted right
# by dx. Images are already normalised, so padding with 0 fills in the mean colour.
def shift_images(images, dx, dy):
    p = max(abs(dx), abs(dy))
    H, W = images.shape[-2:]
    padded = F.pad(images, (p, p, p, p))
    return padded[..., p - dy:p - dy + H, p - dx:p - dx + W]


# We compare with the prediction on the original image, not with the label:
# a wrong prediction that stays the same after shifting still counts as stable.
@torch.no_grad()
def shift_consistency(model, loader, ks=(1, 2, 3, 4, 6, 8)):
    model.eval()
    directions = [(1, 0), (-1, 0), (0, 1), (0, -1)]   # right, left, down, up
    n_same = {k: 0 for k in ks}
    n_total = 0
    for images, _ in loader:
        images = images.to(DEVICE)
        predicted = model(images).argmax(dim=1)
        for k in ks:
            for sx, sy in directions:
                predicted_shifted = model(shift_images(images, k * sx, k * sy)).argmax(dim=1)
                n_same[k] += (predicted_shifted == predicted).sum().item()
        n_total += len(images)
    return {k: n_same[k] / (n_total * len(directions)) for k in ks}

# ---- 6. Saving and loading results ----

RESULTS_DIR = Path('results')


# lr and n_epochs are part of the name, so a short test run or a tuning run
# can never be read back as the result of the full experiment.
def make_run_name(pool, augment, max_shift, seed, lr, n_epochs, n_blocks):
    aug = f'aug{max_shift}' if augment else 'noaug'
    return f'valsplit42_{pool}_{aug}_d{n_blocks}_lr{lr}_e{n_epochs}_seed{seed}'


# JSON turns the integer keys of the consistency dictionary into strings,
# so they are turned back into integers when the file is read.
def run_experiment(pool='max', augment=False, max_shift=4, seed=0, lr=0.05, n_epochs=30,
                   n_blocks=3, quick=True):
    settings = {'pool': pool, 'augment': augment, 'max_shift': max_shift, 'seed': seed,
                'lr': lr, 'n_epochs': n_epochs, 'n_blocks': n_blocks}
    name = make_run_name(**settings)
    json_path = RESULTS_DIR / f'{name}.json'

    if quick and json_path.exists():
        with open(json_path) as f:
            results = json.load(f)
        results['consistency'] = {int(k): c for k, c in results['consistency'].items()}
        return results

    train_loader, val_loader, test_loader = get_loaders(
        augment=augment,
        max_shift=max_shift,
        seed=seed
    )
    model = build_model(pool=pool, seed=seed, n_blocks=n_blocks)
    history = train(model, train_loader, val_loader, lr=lr, n_epochs=n_epochs)
    results = {'settings': settings,
           'test_acc': evaluate(model, test_loader),
           'consistency': shift_consistency(model, test_loader),
           'history': history}

    RESULTS_DIR.mkdir(exist_ok=True)
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    torch.save(model.state_dict(), RESULTS_DIR / f'{name}.pt')
    return results


# Only the weights are saved, so old files still load after the model code changes,
# as long as the layers keep their names and shapes.
def load_model(results):
    settings = results['settings']
    model = build_model(pool=settings['pool'], seed=settings['seed'], n_blocks=settings['n_blocks'])
    weights = torch.load(RESULTS_DIR / f'{make_run_name(**settings)}.pt', map_location=DEVICE)
    model.load_state_dict(weights)
    model.eval()
    return model
