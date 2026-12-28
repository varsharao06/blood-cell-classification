"""Evaluate the original Colab checkpoint or train a new eight-output model."""
import argparse
from collections import Counter
import hashlib
from io import BytesIO
import json
from pathlib import Path
import random
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import tensorflow as tf

LABELS = ("basophil", "eosinophil", "erythroblast", "ig", "lymphocyte",
          "monocyte", "neutrophil", "platelet")
ORIGINAL = (1, 5, 6, 7, 9, 10, 11, 12)
NAMES = ("Basophil", "Eosinophil", "Erythroblast", "Immature granulocyte",
         "Lymphocyte", "Monocyte", "Neutrophil", "Platelet")
SOURCE = "https://api.kaggle.com/v1/datasets/download/unclesamulus/blood-cells-image-dataset"
ARCHIVE_HASH = "45db4d5a9dff422ef7b91835422424962156c2c199dafc351c6d22f4f473fadf"
WEIGHTS_HASH = "c91bba18a92f243b99d95e8bdd29fc0096668df3b01659feffa830290f63e59e"
ARCHIVE = Path("data/blood.zip")
WEIGHTS = Path("private/model.weights.h5")


def verify(path, digest):
    with Path(path).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected file contents for {path}. Check the source and version.")


def get_data(path=ARCHIVE):
    path = Path(path)
    if not path.exists():
        from tempfile import TemporaryDirectory
        import shutil
        path.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=path.parent) as tmp:
            dest = Path(tmp) / "blood.zip"
            with urlopen(SOURCE, timeout=180) as r, dest.open("wb") as f:
                shutil.copyfileobj(r, f)
            verify(dest, ARCHIVE_HASH)
            dest.replace(path)
    else:
        verify(path, ARCHIVE_HASH)
    return path


def split_data(archive):
    """Recreate the class-wise splitfolders ratio with a fresh seed per folder."""
    result = {part: [] for part in ("train", "validation", "test")}
    paths = archive.namelist()
    for idx, label in enumerate(LABELS):
        names = sorted(p for p in paths if p.startswith(f"bloodcells_dataset/{label}/")
                       and p.lower().endswith(".jpg") and p.count("/") == 2)
        if not names:
            raise ValueError(f"Missing folder for {label}")
        random.Random(42).shuffle(names)
        i = int(len(names) * .70)
        j = i + int(len(names) * .15)
        for part, values in zip(result, (names[:i], names[i:j], names[j:])):
            result[part].extend((name, idx) for name in sorted(values))
    if tuple(map(len, result.values())) != (11959, 2561, 2572):
        raise ValueError("Unexpected split sizes")
    return result


def preprocess(image):
    """Match flow_from_directory's RGB conversion, nearest resize and rescale."""
    image = image.convert("RGB").resize((224, 224), Image.Resampling.NEAREST)
    return np.asarray(image, dtype=np.float32) * np.float32(1 / 255)


def load_image(archive, name):
    with Image.open(BytesIO(archive.read(name))) as image:
        return preprocess(image)


def network(reference, pretrained=True):
    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3), include_top=False,
        weights=None if reference or not pretrained else "imagenet")
    backbone.trainable = False
    layers = tf.keras.layers
    return tf.keras.Sequential([backbone, layers.GlobalAveragePooling2D(),
                                layers.Dense(256, activation="relu"), layers.Dropout(.3),
                                layers.Dense(18 if reference else 8, activation="softmax")])


def load_model(reference, path):
    if reference:
        verify(path, WEIGHTS_HASH)
    model = network(reference, pretrained=False)
    model.load_weights(path)
    return model


def decode(scores):
    """Return all cell scores unchanged. Reject any non-cell winner."""
    scores = np.asarray(scores)
    if scores.ndim != 2 or scores.shape[1] not in (8, 18):
        raise ValueError("Expected 8 or 18 outputs")
    if not np.isfinite(scores).all() or np.any(scores < 0):
        raise ValueError("Invalid scores")
    np.testing.assert_allclose(scores.sum(axis=1), 1, atol=1e-5)
    cols = ORIGINAL if scores.shape[1] == 18 else tuple(range(8))
    mapping = {col: i for i, col in enumerate(cols)}
    winners = np.array([mapping.get(int(c), 8) for c in scores.argmax(axis=1)])
    return winners, scores[:, cols]


def batches(z, rows, size=32):
    for i in range(0, len(rows), size):
        part = rows[i:i+size]
        yield np.stack([load_image(z, n) for n, _ in part]), np.array([y for _, y in part])


def distinct_indices(z, parts):
    """Keep the first occurrence of each RGB array. Training takes priority."""
    seen = set()
    indices = {}
    for part in ("train", "validation", "test"):
        keep = []
        for i, (path, _) in enumerate(parts[part]):
            with Image.open(BytesIO(z.read(path))) as im:
                key = hashlib.sha256(im.convert("RGB").tobytes()).digest()
            if key not in seen:
                seen.add(key)
                keep.append(i)
        indices[part] = keep
    return indices


def evaluate(model, z, rows):
    predictions = []
    for i, (x, _) in enumerate(batches(z, rows)):
        predictions.append(model(x, training=False).numpy())
        if (i+1) % 20 == 0:
            print(f"{(i+1)*32}/{len(rows)} images", flush=True)
    scores = np.concatenate(predictions)
    return summarize(rows, scores), scores


def summarize(rows, scores):
    y = np.array([label for _, label in rows])
    guess, cell_scores = decode(scores)
    order = list(range(8))
    report = classification_report(y, guess, labels=order, target_names=LABELS,
                                   zero_division=0, output_dict=True)
    cm = confusion_matrix(y, guess, labels=order+[8])[:8]
    result = dict(n=len(rows), correct=int((y == guess).sum()),
                  accuracy=float(accuracy_score(y, guess)),
                  macro_f1=report["macro avg"]["f1-score"],
                  rejected=int((guess == 8).sum()), matrix=cm.tolist(),
                  per_class={label: report[label] for label in LABELS})
    return result


def train(z, parts, out, epochs=10):
    """A new run uses only eight supervised outputs and retains the Colab scaling."""
    tf.keras.utils.set_random_seed(42)
    model = network(False)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    augment = tf.keras.Sequential([tf.keras.layers.RandomFlip("horizontal", seed=42),
                                   tf.keras.layers.RandomRotation(20/360, fill_mode="nearest", seed=42)])
    rng = random.Random(42)

    def dataset(part):
        rows = list(parts[part])

        def stream():
            if part == "train":
                rng.shuffle(rows)
            yield from batches(z, rows)
        sig = (tf.TensorSpec((None, 224, 224, 3), tf.float32), tf.TensorSpec((None,), tf.int64))
        ds = tf.data.Dataset.from_generator(stream, output_signature=sig)
        ds = ds.apply(tf.data.experimental.assert_cardinality((len(rows)+31)//32))
        if part == "train":
            ds = ds.map(lambda x, y: (augment(x, training=True), y))
        return ds.prefetch(1)

    history = model.fit(dataset("train"), validation_data=dataset("validation"), epochs=epochs, shuffle=False)
    model.save_weights(out / "cell.weights.h5")
    (out / "history.json").write_text(json.dumps(history.history, indent=2))
    return model


def run(reference=False, path=ARCHIVE, weights=WEIGHTS, output="runs"):
    out = Path(output) / ("reference" if reference else "eight")
    out.mkdir(parents=True, exist_ok=True)
    with ZipFile(get_data(path)) as z:
        parts = split_data(z)
        keep = distinct_indices(z, parts)
        clean = {k: [rows[i] for i in keep[k]] for k, rows in parts.items()}
        if not reference:
            parts = clean
        model = load_model(True, weights) if reference else train(z, parts, out)
        result = dict(labels=LABELS, outputs=int(model.output_shape[-1]),
                      counts={k:dict(Counter(LABELS[i] for _, i in rows))
                              for k, rows in parts.items()})
        result["distinct_counts"] = {k:len(v) for k, v in clean.items()}
        for part in ("validation", "test"):
            report, scores = evaluate(model, z, parts[part])
            result[part] = report
            if reference:
                result["distinct_" + part] = summarize(clean[part], scores[keep[part]])
            print(part, report["correct"], report["n"], report["accuracy"], flush=True)
            np.save(out / (part + ".npy"), scores)
        (out / "metrics.json").write_text(json.dumps(result, indent=2)+"\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", action="store_true", help="Use verified original weights")
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    args = parser.parse_args()
    run(args.reference, args.archive, args.weights)
