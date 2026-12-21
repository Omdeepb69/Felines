# Felines

**Draw anything, get a cat.** Felines-1 is a small sketch-to-cat diffusion model, trained from
scratch on two free Kaggle T4 GPUs. The website runs it entirely in your browser: you draw, and a
cat condenses out of noise along your lines.

- **Website:** https://omdeepb69.github.io/Felines/
- **Model:** [omdeep22/Felines-1 on Hugging Face](https://huggingface.co/omdeep22/Felines-1)

## How it works

- **Model:** a 57.5M-parameter U-Net with self-attention, trained with rectified flow matching
  at 128×128. It reads your drawing as two channels: the lines, and how far each pixel is from
  the nearest line.
- **Data:** cat photos from AFHQ, Oxford-IIIT Pet and Microsoft Cats vs Dogs, each cut out onto
  white. Human-like training sketches are generated from each cat's outline and inner edges, then
  made wobbly, gappy and messy so the model learns to treat any drawing as a hint.
- **In the browser:** the model is exported to ONNX with 8-bit weights (about 58 MB, one scale per
  output channel, unpacked to 32-bit while loading) and run with ONNX Runtime Web, on the
  graphics card through WebGPU when available, otherwise on the processor. Sampling is 8 or 16
  Heun steps (6 on slow devices), with guidance on the sketch only in the noisy part of the run, so
  later steps cost half. The page times one model call when it starts and shows honest estimates.
- **Small drawings:** the drawing is enlarged to fill the model's 128×128 frame, the cat is made at
  that size, then scaled back into the spot and size you drew. A tiny sketch gets a detailed tiny cat.
- **Display:** the 128 px result is cleaned (near-white turned white), scaled up smoothly to 512 px
  and lightly sharpened.
- **Multi-core:** `sw.js` adds the cross-origin isolation headers GitHub Pages cannot send, so ONNX
  Runtime can use up to 4 processor cores. ONNX Runtime Web is served from `docs/ort/` for this.

## What's in this repo

| Path | What it is |
|---|---|
| `docs/` | The website (served by GitHub Pages), with ONNX Runtime Web 1.31.1 in `docs/ort/` (MIT, Microsoft) |
| `kaggle/sketch2cat.py` | One-cell Kaggle training script (also as `.ipynb`) |
| `kaggle/test_cell.py` | Cell that tests a trained model on real doodles |
| `kaggle/push_to_hf_cell.py` | Cell that publishes the model and its model card to Hugging Face |
| `kaggle/prepare_browser_model_cell.py` | Cell that exports `model.onnx` for the website and uploads it |
| `kaggle/stage1_doodle_cats.py` | The earlier, simpler doodle-cat model (also as `.ipynb`) |
| `tools/export_onnx.py` | The ONNX exporter (weights stored as int8 or fp16, maths in fp32) |
| `tools/compare_weights.py` | Makes the same cats with the int8 and fp16 exports and measures the difference |
| `tools/build_deploy_cell.py` | Rebuilds `kaggle/prepare_browser_model_cell.py` around the exporter |

## Running the website locally

Serve `docs/` with any static server, for example `python3 -m http.server -d docs`, and open it.
Two optional URL parameters: `?model=<url of a model.onnx>` and `?backend=wasm` to force the
processor path.

## Limits

128×128 output, faces better than full bodies, and it only knows cats. On a processor without
WebGPU, a Quick cat took about 30 seconds on a desktop processor in testing; phones are slower, and the page
shows its own estimate once the model is ready.

## Credits and licence

The code in this repository is MIT licensed (see `LICENSE`). The model weights are not covered
by it: the Felines-1 weights are licensed CC BY-NC 4.0 (non-commercial), because the training data
includes AFHQ (CC BY-NC 4.0) and Microsoft Cats vs Dogs (no stated licence). Oxford-IIIT Pet is
CC BY-SA 4.0. Example doodles are from [Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset)
by Google, CC BY 4.0. A pretrained torchvision DeepLabV3 model was used only to cut cats out of
photos while preparing the data.
