# Green grader

Offline screen for a photo of green coffee. It finds bean candidates, labels each one normal, broken, black, or insect-damaged, and reports percentages with the uncertainty spelled out. A short retrieval index can sit in front of a 1.5B instruct model when that file is present. Nothing in the request path calls the network.

This is not an official ECX or ECTA grade. Cup quality, moisture, odor, color points, shape-and-make, and screen size are not measured.

## What is in the box

| Piece | Role |
| --- | --- |
| `greengrader.vision` | Resize, CLAHE, classical foreground mask, watershed split, color and shape features |
| `greengrader.models` | Balanced logistic regression on those features, a three-block CNN, ONNX FP32 and INT8 export |
| `greengrader.stats` | Wilson intervals and a cluster bootstrap |
| `greengrader.grade` | Defect-point lookup from the October 2010 ECX coffee contracts, only if you assert that the photo is the grading sample |
| `greengrader.language` | TF-IDF retrieval over `knowledge/grading_notes.md`. No embedding model is loaded |
| `greengrader.app` | FastAPI upload page |
| `greengrader.unicamp_pipeline` | Local UNICAMP train/eval runner writing separately to `models/unicamp/` and `results/unicamp_vision_eval.json` |
| `notebooks/train_unicamp_vision.ipynb` | Standalone GPU training on the UNICAMP crops (classical + CNN + ONNX FP32/INT8 + test eval), with checkpoint resume |
| `notebooks/qlora_qwen.ipynb` | Standalone QLoRA on Qwen2.5-1.5B-Instruct (prompt + padding masked with `-100`), with checkpoint resume and optional GGUF export cell |

The local weights produced by `python -m greengrader.pipeline` are fit on painted shapes. A review contact sheet is written to `results/synthetic_review_sheet.jpg`. Those pixels are not coffee, and they are not mixed into the UNICAMP split.

## Data that was checked

UNICAMP green-bean images, DOI [10.25824/redu/8BNEOD](https://redu.unicamp.br/dataset.xhtml?persistentId=doi:10.25824/redu/8BNEOD). The Dataverse API for that persistent id returns license **CC BY-NC 4.0**. The metadata table (`grains_metadata.tab`, 3,672 rows, labels 1–9, 408 images each) was downloaded. Label names in the dataset description match the map in `labels.py`: 1 sound, 2 peaberry, 3 black, 4 immature, 5 sour, 6 shell, 7 shell-center, 8 broken, 9 insect. The image archive `grains.zip` (Dataverse file id 24416) is downloaded by the pipeline only when you fetch it. Until those files are on disk, UNICAMP accuracy is **not yet run**.

Peaberry is a whole bean, so the four-class head maps it to normal and keeps the source name. Immature, sour, shell, and shell-center stay out of scope.

The defect tables are the washed-commercial and unwashed-commercial columns in *ECX Coffee Contracts*, October 2010. A public copy of that PDF is [solino-coffee.com/media/kaffeeboerse-aethiopien.pdf](https://www.solino-coffee.com/media/kaffeeboerse-aethiopien.pdf). Primary defects there are full black, full sour, fungus attacked, foreign matter, and insect damaged. Slight insect damage and partial black are secondary. The pages checked do not state the sample mass next to the count, so a photo is not converted into points unless you tick “grading sample”, and even then the points are partial.

The language model named for the laptop comparison is [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) (Apache-2.0). The quantized file used by `llm_eval.py` is `qwen2.5-1.5b-instruct-q4_k_m.gguf` from [Qwen/Qwen2.5-1.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF). Bartowski also publishes `Qwen2.5-1.5B-Instruct-Q4_K_M.gguf` under an Apache-2.0 model card. Neither file is downloaded by the tests. QLoRA and the GGUF comparison stay **not yet run** until those artifacts exist.

## Run it on the Mac

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev,train]"
.venv/bin/python -m greengrader.pipeline
.venv/bin/pytest
.venv/bin/uvicorn greengrader.app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 . The server loads one vision classifier at a time and does not load the language model.

```bash
mkdir -p models
curl -L -o models/qwen2.5-1.5b-instruct-q4_k_m.gguf \
  https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf
.venv/bin/pip install -e ".[llm]"
.venv/bin/python -m greengrader.llm_eval
```

That process is the only one that should be alive while the GGUF is loaded. Context is capped at 2048 tokens and GPU layers are set to 0 so the 8 GB machine is not asked to hold a vision net and a language model together. Expect the Q4 file plus KV cache to sit near 2 GB. If `llama-cpp-python` fails to build, the eval file records the error and does not invent scores.

Docker, after the local models exist:

```bash
docker build -t greengrader .
docker run --rm -p 8000:8000 greengrader
```

The image does not include UNICAMP photos or GGUF weights.

## Cloud notebooks

`notebooks/train_unicamp_vision.ipynb` is standalone (does not require cloning `greengrader`). It mounts Google Drive when it sees Colab, otherwise it writes under `/kaggle/working/greengrader`. It downloads the metadata and `grains.zip` if they are missing, extracts them, verifies zero group leakage across splits, trains the balanced logistic baseline and `TinyBeanCNN` (resuming from `checkpoints/bean_cnn.pt` when already present), exports FP32 and INT8 ONNX, and writes `results/unicamp_vision_eval.json`.

`notebooks/qlora_qwen.ipynb` is standalone. It loads Qwen2.5-1.5B-Instruct in 4-bit NF4, attaches a LoRA of rank 16 on the attention projections, masks prompt and padding tokens with `-100`, and trains on `src/greengrader/knowledge/sft.jsonl` (falling back to the embedded copy of those same four repo-written pairs when run outside the repo). Those pairs are not cupper labels. The adapter is saved every epoch. If `adapter/adapter_config.json` or a Trainer checkpoint is already in the Drive folder, the next run continues from it. An optional final cell (guarded by `RUN_EXPORT = False`) merges the adapter and converts it to f16 GGUF via `llama.cpp` for subsequent quantization to `qwen25-1.5b-qlora-q4.gguf`.

Copy `bean_cnn.onnx`, `bean_cnn_int8.onnx`, `classical.joblib`, `metadata.json`, and a QLoRA GGUF named `qwen25-1.5b-qlora-q4.gguf` back into `models/` before expecting the laptop eval to say `ran`.

To run UNICAMP training locally once `data/raw/unicamp/grains.zip` is present:

```bash
.venv/bin/python -m greengrader.unicamp_pipeline
```

That writes separately to `models/unicamp/` and `results/unicamp_vision_eval.json` so synthetic weights and UNICAMP weights are never mixed or silently overwritten.

## Numbers that exist, and numbers that do not

`results/vision_eval.json` is written by the local pipeline. Its `dataset` field is `synthetic_painted_geometry`. Read the accuracy there as a check that the code path learns its own paint, not as a defect rate for Ethiopian coffee.

GPU timing of the ONNX file is **not yet run**. The CPU block in `results/benchmark_cpu.json` is filled only after `python -m greengrader.pipeline` finishes on this machine.

`results/llm_eval.json` is filled only by `python -m greengrader.llm_eval`. Missing GGUF files are stored as `not_yet_run`.

## Theory

### Intersection over union and mAP

A detector emits a box and a score. A ground-truth box is a box a person (or, here, the painter) marked. Intersection over union is the area of the overlap divided by the area of the union:

\[
\mathrm{IoU} = \frac{|A \cap B|}{|A \cup B|}
\]

Identical boxes score 1. Boxes that miss score 0. A detection is counted as a true positive only when its IoU with an unmatched ground-truth box in the same image is at least a threshold, usually 0.5, and the classes agree. Each ground-truth box can be matched once. Extra boxes are false positives. Missed beans are false negatives, and they show up because recall divides by the number of ground-truth boxes, not by the number of detections.

Sort the detections by score, walk down the list, and you get a precision-recall curve. Average precision is the area under that curve after precision is forced to be non-increasing as recall grows (the all-point interpolation used by Pascal VOC from 2010). Mean average precision at a single threshold, written AP50 when the threshold is 0.5, is the unweighted mean of those areas over classes that have at least one ground-truth box. COCO mAP is a different number: it averages AP from IoU 0.50 to 0.95 in steps of 0.05, and it weights by area ranges. This repository reports the single-threshold mean. A high AP50 can still hide boxes that are only loosely on the bean.

Mask IoU is the same ratio on pixels. It is stricter about edges and ignores how the box was padded. The classical segmenter is a proposal generator. Its IoU on painted scenes measures whether the threshold and the watershed split recover the ellipses that were drawn. It does not measure performance on a crowded wet mill table, where beans touch, parchment flakes, and the background is not a flat sheet.

### Cross-entropy

The CNN ends in four logits, one per class. Softmax turns them into a distribution \(p\). If the training label is class \(y\), cross-entropy is \(-\log p_y\). It is large when the model puts little mass on the right class and near zero when it is almost sure and right. The training loop minimizes the mean of that term, with class weights inverse to the count so a rare defect is not ignored. Early stopping watches the same loss on the validation split. A lower loss is not accuracy: a model can be confidently wrong, and the loss then punishes it, but two models with the same accuracy can have very different losses if one is calibrated and the other is not.

The logistic baseline minimizes a linear version of the same idea on twelve hand-built features (color means, darkness, circularity, solidity, holes). Those features are a bet about the image. If insect damage is a pale scar rather than a dark hole, the feature is blind and no amount of cross-entropy on the logistic head will see it. The CNN can in principle use other cues, and it can also memorize the background of the crop. That is why faces of the same bean stay in one split: the group id in the UNICAMP table is the split key, not the filename.

### LoRA

A full fine-tune of a 1.5B model writes a new copy of every weight. Rank-decomposition adapters do not. For a frozen matrix \(W\), LoRA trains a low-rank update \(BA\) with \(B \in \mathbb{R}^{d \times r}\), \(A \in \mathbb{R}^{r \times k}\), and \(r\) much smaller than \(d\) and \(k\) (here \(r = 16\) on the attention projections). The forward pass uses \(W + BA\). The number of new parameters is \(r(d+k)\) per adapted matrix instead of \(dk\). QLoRA keeps the frozen base in 4-bit NF4 and trains the adapter in higher precision, which is what makes the notebook fit a free GPU.

The adapter can only move the model inside that low-rank family. If the base model does not already know a fact, a rank-16 update on a few dozen short answers will not install a grading standard. It will mostly change the style of the reply toward the four demonstration answers. That is why the comparison has four cells and not a claim that fine-tuning is better: base, base plus the retrieved notes, the adapter, and the adapter plus the same notes. Retrieval puts the October 2010 sentences into the prompt. The adapter does not contain those sentences unless training happened to echo them. Token F1 and fact recall in `llm_eval.py` check whether required strings appear. They are not a cupping score, and they reward copying the note.

### Quantization error

The CNN is exported as FP32 ONNX and then quantized. Static INT8 measures a scale and a zero-point from calibration chips so that both weights and activations are integers. Dynamic INT8 quantizes weights ahead of time and scales activations at runtime. The pipeline writes both and keeps the file whose argmax agrees more often with FP32 on the calibration chips. The string in `metadata.json` is the method that was kept, including those agreement rates.

A quantized value is \(s(q - z)\) with integer \(q\). The error on one weight is at most half a bin, but the error that matters is the error after it has been multiplied and added through the network. For a classifier that is already unsure, a bin edge can flip the argmax. That is why FP32 and INT8 are scored on the same chips and why a smaller file is not reported as equal accuracy unless the eval file says so. The laptop budget is the reason to accept that risk: an INT8 vision file is what the API is meant to load.

GGUF Q4_K_M is a different quantizer, applied to the language model by the publisher of the GGUF file. It stores most weights at about 4 bits with a few blocks at higher precision. Perplexity usually rises a little. On a grading prompt the failure mode is not a tiny perplexity gap. It is a dropped negation (“not an official grade”) or a made-up moisture number. The eval therefore looks for required facts rather than for log-loss. Until that file is on disk, there is no measured gap to quote.

### Confidence intervals, and why one photo is one observation

Suppose \(k\) beans out of \(n\) are labeled black, and suppose each bean were an independent coin. The Wilson interval recenters the estimate and stays inside 0 and 1 when \(k\) is 0 or \(n\), which a plain normal approximation does not. For \(k\) successes the center and half-width are

\[
\frac{\hat p + z^2/2n}{1+z^2/n}
\pm
\frac{z}{1+z^2/n}
\sqrt{\hat p(1-\hat p)/n + z^2/4n^2}
\]

with \(z = 1.96\) for a nominal 95% interval. “Nominal” is doing real work. The interval has about 95% coverage only if the trials are independent Bernoulli draws and the labels are correct. Beans in one scoop are not independent. They share variety, process, a bag, the way they were poured, and the light in the photograph. A model that paints a whole tray too dark moves every bean together. The errors are a cluster, not \(n\) errors.

The cluster bootstrap resamples whole photos and only then recomputes the percentage. With two or more photos it can widen the interval to something that reflects tray-to-tray swing. With one photo every resample is the same photo, so the interval is not identifiable. The code returns `not_identifiable` instead of a fake band. Even with many photos the bootstrap does not include the chance that the classifier is wrong, the chance that the mask ate half a bean, or the gap between pixel area and a weighed secondary-defect percentage. The October 2010 secondary column is a weight share. This program uses segmented area inside the frame. Those are not the same measurement.

So a sentence like “black is 4% (Wilson 1–10%)” is a statement about labels inside that frame under an independence assumption. It is not a statement about the lot, and it is not a grade.

## Layout of a decision

1. The mask proposes regions. It can merge two beans or drop a dark one on a dark tray.
2. A classifier, rules or a trained head, assigns one of four names. Rules are fixed thresholds, not probabilities.
3. Counts become percentages. Wilson is bean-level. The cluster interval is withheld when there is only one photo.
4. Defect points from 2010 are looked up only if you say this frame is the grading sample. Insect and black are both treated as primary, which over-counts slight insect damage and partial black.
5. The written report repeats those limits. The language-model path, when you run it, is a separate process.

## What still needs you

- Look at `results/synthetic_review_sheet.jpg` and say whether the painted black, broken, and spotted beans match the words you would use. The generator will not be treated as real coffee either way.
- Run the two notebooks on Colab or Kaggle. They need your login. They checkpoint to Drive or to the Kaggle working directory and resume.
- If you want the on-laptop language-model table, download the Q4 GGUF into `models/` and run `python -m greengrader.llm_eval` while nothing else heavy is open.
