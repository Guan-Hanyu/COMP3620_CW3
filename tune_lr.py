import csv
from pathlib import Path

from cw3 import get_loaders, build_model, train

LEARNING_RATES = [0.01, 0.05, 0.1]

CONDITIONS = [
    ("max", False),
    ("max", True),
    ("blur", False),
    ("blur", True),
]

SEED = 0
WIDTH = 64
N_BLOCKS = 3
EPOCHS = 30
BATCH_SIZE = 128

OUTPUT = Path("results/lr_tuning.csv")
OUTPUT.parent.mkdir(exist_ok=True)

completed = set()

if OUTPUT.exists():
    with OUTPUT.open("r", newline="") as f:
        for row in csv.DictReader(f):
            completed.add(
                (row["pool"], row["augment"], float(row["lr"]))
            )

for pool, augment in CONDITIONS:
    for lr in LEARNING_RATES:
        key = (pool, str(augment), lr)

        if key in completed:
            print(f"Skipping completed experiment: {key}")
            continue

        print(f"\nRunning: pool={pool}, augment={augment}, lr={lr}")

        train_loader, val_loader, _ = get_loaders(
            augment=augment,
            seed=SEED,
            batch_size=BATCH_SIZE
        )

        model = build_model(
            pool=pool,
            seed=SEED,
            width=WIDTH,
            n_blocks=N_BLOCKS
        )

        history = train(
            model,
            train_loader,
            val_loader,
            lr=lr,
            n_epochs=EPOCHS
        )

        result = {
            "pool": pool,
            "augment": str(augment),
            "lr": lr,
            "best_val_acc": max(history["val_acc"]),
            "final_val_acc": history["val_acc"][-1]
        }

        file_exists = OUTPUT.exists()

        with OUTPUT.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=result.keys())

            if not file_exists:
                writer.writeheader()

            writer.writerow(result)

        print(f"Saved result: {result}")

print("\nLearning rate tuning completed!")