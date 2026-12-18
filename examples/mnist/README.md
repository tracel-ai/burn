# MNIST

The example is showing you how to:

- Define your own custom module (MLP).
- Create the data pipeline from a raw dataset to a batched multi-threaded fast DataLoader.
- Configure a learner to display and log metrics as well as to keep training checkpoints.

The example can be run like so:

```bash
git clone https://github.com/tracel-ai/burn.git
cd burn
# Use the --release flag to really speed up training.
echo "Using flex backend"
cargo run -p mnist --example mnist --release --features flex                   # CPU Flex Backend - f32
echo "Using vulkan backend"
cargo run -p mnist --example mnist --release --features vulkan
```

## Captured SGD

Train a linear classifier for one epoch on fixed batches of 100 and report test accuracy.

```bash
cargo run -p mnist --example captured-sgd --release --features capture,flex
BURN_DEVICE=cuda cargo run -p mnist --example captured-sgd --release --features capture,cuda
```

The learner accumulates four batches per momentum SGD update. Burn records the
microbatch computation and the optimizer update separately. Flex interprets the
recorded operations. CUDA can replay them on the GPU.
