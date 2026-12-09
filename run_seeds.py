from cw3 import run_experiment

# Change POOL and AUGMENT to run each of the four conditions
POOL = "blur"
AUGMENT = True
SEEDS = [0, 1, 2]

for seed in SEEDS:
    print(f"\nRunning: pool={POOL}, augment={AUGMENT}, seed={seed}")

    result = run_experiment(
        pool=POOL,
        augment=AUGMENT,
        max_shift=4,
        seed=seed,
        lr=0.1,
        n_epochs=30,
        n_blocks=3,
        quick=True,
    )

    print(f"Seed {seed}: Test Accuracy = {result['test_acc']:.4f}")
    print(f"Shift Consistency = {result['consistency']}")

print("\nBatch completed!")