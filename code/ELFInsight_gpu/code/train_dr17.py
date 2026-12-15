#!/usr/bin/env python3
"""
Train the ELFInsight autoencoder on the benign dataset (paper Sec. 5.2-5.3).

The model is DeepReflect's 1D U-Net autoencoder (github evandowning/deepreflect,
autoencoder/autoencoder.py) with only the feature count changed: 18 DeepReflect features
-> 17 ELFInsight features (paper Table 4). Everything else follows DeepReflect's defaults:
kernel 24, stride 1, width factor 2, Adam lr 1e-4 divided by 10 every 2 epochs, MSE loss,
batch 10, 10 epochs, best checkpoint by val_mse. Input length is the paper's 18,000 blocks
(Sec. 5.3.6): longer binaries are truncated, shorter ones zero-padded, as in DeepReflect's
dr.py generator. Features are divided by the training-set maximum (finalize_dataset.py normalize).

Usage
  .venv-train/bin/python -I train_dr17.py --bench --batch-size 10        # memory / speed check
  .venv-train/bin/python -I train_dr17.py --out runs/dr17                # full training
  .venv-train/bin/python -I train_dr17.py --out runs/smoke --limit 40 --epochs 1 --max-bb 2048
"""
import argparse
import math
import os
import resource
import sys
import time

DS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dataset", "benign_debian")
N_FEAT = 17


def define_model(kernel_size, strides, max_len, n_feat=N_FEAT, factor=2):
    """DeepReflect autoencoder.define_model(), 18 -> n_feat input/output channels."""
    import tensorflow as tf
    L = tf.keras.layers

    def conv(n, x, k=kernel_size, act="relu"):
        return L.Conv1D(n, kernel_size=k, strides=strides, activation=act, padding="same",
                        kernel_initializer="he_normal")(x)

    inputs = tf.keras.Input(shape=(max_len, n_feat))
    conv1 = conv(64 * factor, conv(64 * factor, inputs))
    pool1 = L.MaxPooling1D(pool_size=2, strides=2)(conv1)
    conv2 = conv(128 * factor, conv(128 * factor, pool1))
    pool2 = L.MaxPooling1D(pool_size=2, strides=2)(conv2)
    conv3 = conv(256 * factor, conv(256 * factor, pool2))
    pool3 = L.MaxPooling1D(pool_size=2, strides=2)(conv3)
    conv4 = conv(512 * factor, conv(512 * factor, pool3))
    drop4 = L.Dropout(0.5)(conv4)
    pool4 = L.MaxPooling1D(pool_size=2, strides=2)(drop4)
    conv5 = conv(1024 * factor, conv(1024 * factor, pool4))
    drop5 = L.Dropout(0.5)(conv5)

    up6 = conv(512 * factor, L.UpSampling1D(size=2)(drop5))
    conv6 = conv(512 * factor, conv(512 * factor, L.concatenate([drop4, up6], axis=2)))
    up7 = conv(256 * factor, L.UpSampling1D(size=2)(conv6))
    conv7 = conv(256 * factor, conv(256 * factor, L.concatenate([conv3, up7], axis=2)))
    up8 = conv(128 * factor, L.UpSampling1D(size=2)(conv7))
    conv8 = conv(128 * factor, conv(128 * factor, L.concatenate([conv2, up8], axis=2)))
    up9 = conv(64 * factor, L.UpSampling1D(size=2)(conv8))
    conv9 = conv(64 * factor, conv(64 * factor, L.concatenate([conv1, up9], axis=2)))
    conv9 = conv(n_feat * factor, conv9)
    conv10 = L.Conv1D(n_feat, 1, activation="tanh")(conv9)

    model = tf.keras.Model(inputs=inputs, outputs=conv10)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4), loss="mse", metrics=["mse"])
    return model


def load_block_matrix(path, max_len, maximum):
    """dr.py DR.generator(): first max_len blocks, drop address column, zero-pad, divide by max."""
    import numpy as np
    b = np.zeros((max_len, N_FEAT), dtype=np.float32)
    a = np.load(path, allow_pickle=False)
    if len(a) == 0:
        return None
    a = a[:max_len, 1:]
    b[:len(a)] = a
    return b / maximum


def generator(files, batch_size, max_len, maximum):
    import numpy as np
    x = []
    while True:
        for fn in files:
            b = load_block_matrix(fn, max_len, maximum)
            if b is None:
                continue
            x.append(b)
            if len(x) == batch_size:
                arr = np.stack(x)
                yield arr, arr
                x = []


def peak_rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def bench(args):
    import numpy as np
    model = define_model(args.kernel, args.strides, args.max_bb)
    print(f"params={model.count_params() / 1e6:.1f}M  input=({args.max_bb}, {N_FEAT})  batch={args.batch_size}", flush=True)
    rng = np.random.default_rng(0)
    x = rng.random((args.batch_size, args.max_bb, N_FEAT), dtype=np.float32) * 0.01
    times = []
    for i in range(args.bench_steps):
        t = time.time()
        loss = model.train_on_batch(x, x)
        times.append(time.time() - t)
        print(f"  step {i + 1}: {times[-1]:.1f}s  peak RSS {peak_rss_gb():.2f} GB", flush=True)
    steady = times[1:] or times
    per_step = sum(steady) / len(steady)
    steps = 1601 // args.batch_size
    print(f"RESULT batch={args.batch_size} sec/step={per_step:.1f} peakRSS={peak_rss_gb():.2f}GB "
          f"epoch(1601 train)~{per_step * steps / 3600:.1f}h (+validation)", flush=True)


def train(args):
    import numpy as np
    import tensorflow as tf
    ds = os.path.abspath(args.dataset)
    files = {}
    for split in ("train", "test"):
        with open(os.path.join(ds, f"{split}.txt")) as f:
            files[split] = [l.strip() for l in f if l.strip()]
        if args.limit:
            files[split] = files[split][:args.limit if split == "train" else max(1, args.limit // 4)]
    maximum = np.load(os.path.join(ds, "normalize_vec17_max.npy")).astype(np.float32)
    assert maximum.shape == (N_FEAT,), maximum.shape

    os.makedirs(args.out, exist_ok=True)
    model = define_model(args.kernel, args.strides, args.max_bb)
    print(f"params={model.count_params() / 1e6:.1f}M train={len(files['train'])} test={len(files['test'])} "
          f"max_bb={args.max_bb} batch={args.batch_size} epochs={args.epochs}", flush=True)

    base = float(model.optimizer.learning_rate.numpy())
    callbacks = [
        tf.keras.callbacks.LearningRateScheduler(lambda epoch: base / 10.0 ** (epoch // 2)),
        tf.keras.callbacks.ModelCheckpoint(os.path.join(args.out, "dr17_best.keras"), monitor="val_mse",
                                           verbose=1, save_best_only=True, mode="min"),
        tf.keras.callbacks.BackupAndRestore(os.path.join(args.out, "backup")),   # resume after interruption
        tf.keras.callbacks.CSVLogger(os.path.join(args.out, "history.csv"), append=True),
    ]
    model.fit(
        generator(files["train"], args.batch_size, args.max_bb, maximum),
        steps_per_epoch=len(files["train"]) // args.batch_size,
        epochs=args.epochs,
        validation_data=generator(files["test"], args.batch_size, args.max_bb, maximum),
        validation_steps=int(math.ceil(len(files["test"]) / args.batch_size)),
        callbacks=callbacks,
        verbose=2,
    )
    print(f"peak RSS {peak_rss_gb():.2f} GB", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=DS)
    ap.add_argument("--out", default="runs/dr17")
    ap.add_argument("--kernel", type=int, default=24)
    ap.add_argument("--strides", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--max-bb", type=int, default=18000)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N training files (smoke test)")
    ap.add_argument("--bench", action="store_true", help="time a few training steps on random data")
    ap.add_argument("--bench-steps", type=int, default=3)
    args = ap.parse_args()
    if args.max_bb % 16:
        sys.exit("--max-bb must be divisible by 16 (four 2x poolings)")
    bench(args) if args.bench else train(args)


if __name__ == "__main__":
    main()
