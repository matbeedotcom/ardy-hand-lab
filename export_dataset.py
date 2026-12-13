"""Publishable data export. Preserve train.npz byte for byte, verify every Parquet column."""
import argparse
import hashlib
from pathlib import Path
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from train import read_data


def export(src, dest):
    read_data(src)
    dest.mkdir(parents=True, exist_ok=False)
    data = dest / "data"
    data.mkdir()
    shutil.copyfile(src, dest / "train.npz")
    with np.load(src, allow_pickle=False) as d:
        assert set(d.files) == {"keys", "frames", "objects", "x", "y", "val"}
        for label, mask in [("train", ~d["val"]), ("validation", d["val"])]:
            rows = dict(row_id=np.flatnonzero(mask), sequence_id=d["keys"][mask],
                        object_id=d["objects"][mask], frame=d["frames"][mask],
                        x=d["x"][mask], y=d["y"][mask])
            columns = {k: pa.array(a.tolist(), type=pa.list_(pa.float32()))
                       if a.ndim == 2 else pa.array(a.tolist()) for k, a in rows.items()}
            file = data / (label + ".parquet")
            pq.write_table(pa.table(columns), file, compression="zstd", row_group_size=512)
            table = pq.read_table(file)
            for key, values in rows.items():
                np.testing.assert_array_equal(values, np.asarray(table[key].to_pylist()))
            print(label, len(table), file.stat().st_size)
    files = [dest / "train.npz", data / "train.parquet", data / "validation.parquet"]
    (dest / "SHA256SUMS").write_text("".join(
        hashlib.sha256(f.read_bytes()).hexdigest() + "  " + f.relative_to(dest).as_posix() + "\n"
        for f in files), encoding="ascii")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export(args.archive, args.destination)
