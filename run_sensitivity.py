from cw3 import run_experiment

# Sensitivity check: reduce augmentation shift from 4 to 2 pixels
CONDITIONS = ["max", "blur"]
SEEDS = [0, 1, 2]

for pool in CONDITIONS:
    for seed in SEEDS:
        print(f"\nRunning sensitivity: pool={pool}, max_shift=2, seed={seed}")

        result = run_experiment(
            pool=pool,
            augment=True,
            max_shift=2,
            seed=seed,
            lr=0.1,
            n_epochs=30,
            n_blocks=3,
            quick=True,
        )

        print(f"Test Accuracy: {result['test_acc']:.4f}")
        print(f"Shift Consistency: {result['consistency']}")

print("\nSensitivity check completed!")