# ===================== TEST THE TRAINED SKETCH-TO-CAT MODEL =====================
# Run this in a NEW cell below the main one. Training must not be running.
# If the session was restarted, first run the main cell with MAX_HOURS = 0.
import glob, os, time
import numpy as np
import torch

assert "SketchUNet" in globals(), "Run the main cell first (with MAX_HOURS = 0 it trains nothing)."
found = [MODEL] if os.path.exists(MODEL) else glob.glob(f"{INPUT}/**/sketch2cat_model.pt", recursive=True)
assert found, "No sketch2cat_model.pt found in /kaggle/working or in the attached inputs."
path = max(found, key=os.path.getmtime)
c = torch.load(path, map_location="cpu", weights_only=True)
model = SketchUNet(c["widths"], c["blocks"])
model.load_state_dict({k: v.float() for k, v in c["model"].items()})
model = model.to(dev).eval()
ck = path.replace("sketch2cat_model.pt", "sketch2cat_checkpoint.pt")
step = torch.load(ck, map_location="cpu", weights_only=True, mmap=True)["step"] if os.path.exists(ck) else "?"
print(f"Testing the model saved {time.ctime(os.path.getmtime(path))} at step {step}")

# Real human doodles from Quick, Draw!, plus a tiny cat, random lines and your own drawings.
tests, names = [], []
def add(strokes, size, x=0.5, y=0.5, name=""):
    tests.append(hint(ink(fit(strokes, size, x, y), 2))); names.append(name)
for word, k in (("cat", 4), ("car", 1), ("dog", 1), ("house", 1), ("fish", 1), ("face", 1)):
    for i, s in enumerate(doodles(word, k + (word == "cat"))[1 if word == "cat" else 0:]):
        add(s, 0.8, name=word)
add(doodles("cat", 6)[5], 0.25, 0.25, 0.75, "tiny cat")
t = np.linspace(0, 1, 20)[:, None]
r = np.random.default_rng(3)
lines = [r.uniform(15, 113, 2) * (1 - t) + r.uniform(15, 113, 2) * t + r.normal(0, 30, 2) * t * (1 - t) * 4 for _ in range(5)]
tests.append(hint(ink(lines, 2))); names.append("random lines")
mine = sorted(p for e in ("png", "jpg", "jpeg", "webp") for p in glob.glob(f"{INPUT}/**/my-drawings/**/*.{e}", recursive=True))[:6]
for p in mine:
    tests.append(read_drawing(p)); names.append(os.path.basename(p))
tests = np.stack(tests)

t0 = time.time()
print("\n1) Columns:", " | ".join(names))
print("   Rows: the drawing, then cats that follow it closely, medium and loosely")
sheet([as_paper(tests), generate(model, tests, 0.15, 1), generate(model, tests, 0.5, 2), generate(model, tests, 0.85, 3)],
      f"{OUT}/test_results.png")
print(f"   ({time.time() - t0:.0f}s for {3 * len(tests)} cats)")

print("\n2) One drawing, 16 different cats (different seeds):")
one = np.repeat(tests[:1], 8, 0)
sheet([as_paper(one), generate(model, one, 0.3, 21), generate(model, one, 0.3, 22)], f"{OUT}/test_variety.png")

print("\n3) No drawing at all (shows what cats it learned):")
blank = np.zeros((8, 2, SIZE, SIZE), np.uint8)
sheet([generate(model, blank, 1.0, 31, guidance=1.0)], f"{OUT}/test_blank.png")

print(f"\nSaved in {OUT}: test_results.png, test_variety.png, test_blank.png")
print("Check: do the cats sit where the lines are? Same size as the drawing (see the tiny cat)? "
      "Recognisable eyes, ears, fur? Different from each other in part 2?")
