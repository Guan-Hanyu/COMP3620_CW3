from cw3 import get_loaders, build_model, train

train_loader, val_loader, _ = get_loaders(
    augment=False,
    seed=0
)

for lr in [0.01, 0.05, 0.1]:
    print(f"\nTesting learning rate: {lr}")

    model = build_model(
        pool='max',
        seed=0,
        width=16
    )

    history = train(
        model,
        train_loader,
        val_loader,
        lr=lr,
        n_epochs=5
    )

    print(f"LR={lr}, Best Validation Accuracy={max(history['val_acc']):.4f}")