from cw3 import get_loaders, build_model, train

train_loader, val_loader, test_loader = get_loaders(
    augment=False,
    seed=0
)

print("Training:", len(train_loader.dataset))
print("Validation:", len(val_loader.dataset))
print("Test:", len(test_loader.dataset))

model = build_model(pool='max', seed=0, width=16)

# Only 1 epoch to check the training pipeline
history = train(
    model,
    train_loader,
    val_loader,
    lr=0.01,
    n_epochs=1
)

print("Validation accuracy:", history['val_acc'][-1])