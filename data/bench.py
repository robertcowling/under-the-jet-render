import os, sys, time; os.environ["UTJ_H"] = "1440"; sys.path.insert(0, "episodes/world-2026"); from film import *
print(G.c.info["GL_RENDERER"], flush=True)
for i, (a, fn, d) in enumerate(CUT):
    z = CUT[i + 1][0] if i + 1 < len(CUT) else DUR; f = int((a + z) / 2 * 60); s = time.time(); im = frame(f); u = time.time(); frame(f + 1); frame(f + 2); print(f"{i:2d} {fn.__name__:9s} {z - a:5.1f} s of film, first {u - s:5.1f} s, then {(time.time() - u) / 2:5.2f} s a frame", flush=True); cv2.imwrite(f"out/b{i:02d}.jpg", im[::2, ::2, ::-1])
