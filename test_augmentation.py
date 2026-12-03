import matplotlib.pyplot as plt
from torchvision import datasets
from cw3 import build_train_transform, CIFAR10_MEAN, CIFAR10_STD

# Load one CIFAR-10 image without transform
dataset = datasets.CIFAR10(
    root='data',
    train=True,
    download=True
)

image, label = dataset[0]

# Build augmentation transform
transform = build_train_transform(
    augment=True,
    max_shift=4
)

# Show original + 5 augmented versions
fig, axes = plt.subplots(1, 6, figsize=(15, 3))

axes[0].imshow(image)
axes[0].set_title("Original")
axes[0].axis("off")

for i in range(1, 6):
    augmented = transform(image)

    # undo normalisation for display
    for c in range(3):
        augmented[c] = augmented[c] * CIFAR10_STD[c] + CIFAR10_MEAN[c]

    augmented = augmented.permute(1, 2, 0).clamp(0, 1)

    axes[i].imshow(augmented)
    axes[i].set_title(f"Aug {i}")
    axes[i].axis("off")

plt.tight_layout()
plt.show()