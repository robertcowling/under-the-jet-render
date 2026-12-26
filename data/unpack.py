"""lay the open data out where the film looks for it"""
import glob, os, numpy as np
D = "cache/gl/world"
for f in glob.glob(D + "/x/*.pack.npz"):
    n = os.path.basename(f)[:-9]; a = np.load(f)["f"]
    if n == "trades": np.save(f"{D}/x/{n}_turn.npy", np.roll(a, a.shape[-1] // 2, -1))
    else: np.save(f"{D}/x/{n}.npy", a)
    os.remove(f)
