import random
import wandb

# start a new wandb run to track this script

run = wandb.init(
    # set-up the entity
    entity="wilfred130-busitema-university",

    # set the wandb project
    project="sample-project-testing",
    config= {
        "learning_rate": 0.02,
        "arcitecture": "CNN",
        "dataset": "CIFAR-100",
        "epochs": 10
    }
)

# simulate training
epochs = 10
offset = random.random() / 5

for epoch in range(2, epochs):
    acc = 1 - 2 **-epoch - random.random() / epoch - offset
    loss = 2**epoch + random.random() / epoch + offset

    # Log metrics to wandb
    run.log({"acc": acc, "loss": loss})


# Finis the run and upload any remaining data
run.finish()