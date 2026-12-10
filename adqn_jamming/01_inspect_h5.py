"""Step 1 - Inspect the ISRJ HDF5 dataset.

Prints every group/dataset with shape, dtype and attributes, and checks how
the complex IQ is stored. Run this first and confirm the names match
config.py before building the subset.

    python 01_inspect_h5.py path/to/isrj_dataset.h5
"""
import sys
import h5py
import numpy as np


def show_attrs(obj, indent):
    for k, v in obj.attrs.items():
        v = v.tolist() if isinstance(v, np.ndarray) else v
        if isinstance(v, bytes):
            v = v.decode()
        print(f"{indent}@{k} = {v}")


def walk(name, obj):
    depth = name.count("/")
    ind = "  " * depth
    if isinstance(obj, h5py.Group):
        print(f"{ind}[group] {name}")
        show_attrs(obj, ind + "  ")
    else:
        print(f"{ind}[dset]  {name}  shape={obj.shape}  dtype={obj.dtype}  "
              f"chunks={obj.chunks}  compression={obj.compression}")
        show_attrs(obj, ind + "  ")


def main(path):
    with h5py.File(path, "r") as f:
        print("== file attributes ==")
        show_attrs(f, "  ")
        print("\n== tree ==")
        f.visititems(walk)

        # Peek at one row of the first group to see complex layout
        g = f[list(f.keys())[0]]
        for key in ("target_iq", "jammer_iq", "rx_iq"):
            if key in g:
                d = g[key]
                row = d[0]
                print(f"\n{key}[0]: shape={row.shape} dtype={row.dtype}")
                if d.dtype.names:
                    print("  compound fields:", d.dtype.names, "-> loader uses r/i fields")
                elif not np.iscomplexobj(row) and row.shape[-1] == 2:
                    print("  last axis = 2 -> loader treats it as (real, imag)")


if __name__ == "__main__":
    import config as C
    main(sys.argv[1] if len(sys.argv) > 1 else C.H5_PATH)