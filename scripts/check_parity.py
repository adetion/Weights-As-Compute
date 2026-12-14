import sys

import numpy as np


def main(a_path, b_path, atol=1e-5):
    a = np.load(a_path)
    b = np.load(b_path)
    if a.shape != b.shape:
        print("shape mismatch: %s vs %s" % (a.shape, b.shape))
        return 1
    diff = float(np.max(np.abs(a - b))) if a.size else 0.0
    print("max_abs_diff=%.3g shape=%s" % (diff, a.shape))
    return 0 if diff <= atol else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], sys.argv[2]))
