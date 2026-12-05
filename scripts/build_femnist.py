"""Build a compact FEMNIST npz (writer-annotated) from the flwrlabs parquet."""
import io

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

SRC = "data/femnist_train.parquet"
DST = "data/femnist.npz"

t = pq.read_table(SRC, columns=["image", "writer_id", "character"])
img = t.column("image").to_pylist()
wid = np.array(t.column("writer_id").to_pylist())
ch = np.array(t.column("character").to_pylist())
chars = sorted(set(ch.tolist()))
cid = {c: i for i, c in enumerate(chars)}
y = np.array([cid[c] for c in ch.tolist()])
xs = np.stack([
    np.asarray(Image.open(io.BytesIO(im["bytes"])).convert("L"), np.uint8)
    for im in img
])
print("raw:", xs.shape, "classes:", len(chars), "writers:", len(set(wid.tolist())))

rng = np.random.RandomState(3)
tr, te = [], []
for c in range(len(chars)):
    ci = rng.permutation(np.where(y == c)[0])
    n_te = min(60, int(0.15 * len(ci)))
    te.extend(ci[:n_te])
    tr.extend(ci[n_te:n_te + 300])
np.savez_compressed(
    DST,
    x_train=xs[tr], y_train=y[tr], w_train=wid[tr],
    x_test=xs[te], y_test=y[te], w_test=wid[te],
    chars=np.array(chars),
)
print("saved npz: train", len(tr), "test", len(te))
