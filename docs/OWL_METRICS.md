# OWL and STAIR-D: comparison with the state of the art

This file collects the task and compute numbers for two 1-bit-class scalar post-training quantizers, on two LLMs and on one vision-language-action (VLA) model.

- **OWL** ("one water level"). Statistics: input Gram matrix of every linear layer, plus diagonal output-side Fisher weights. Quantization: column-sequential error compensation with one step parameter for the whole model, so bits move between matrices and rows by loss sensitivity. Integers are entropy-coded, and the step parameter is bisected to hit a byte budget. Last stage: distillation of the fp16 row and column scales only, with the integers frozen. The file has to be decoded before inference.
- **STAIR-D**. The same statistics, the same single bit price and the same scale calibration, but re-quantized onto a grid that a GPU kernel can run directly. Rows are grouped into bands of 64. Each (band, column) cell stores 0 to 11 bit-planes as fixed 64-bit words, and the depth per column falls in a staircase over the bands. Each depth has its own level table. There is no entropy coder. Two CUDA kernels (decode for 1 to 32 tokens, prefill above that) read the words without building a dense matrix.

How bits per weight (bpw) are counted: real file bytes × 8 / number of quantized weights, with every header, scale and table included.

Hardware: one NVIDIA Blackwell GPU split into MIG slices. Quantization ran on a 24 GB slice, timing on slices with 46 and 94 SMs.

---

## 1. LLMs, OWL (no kernel)

Models: Llama-3.2-1B and Qwen3-1.7B. Baseline: WaterSIC with its fine-tuning stage, with bytes counted by the same rule.

Scores:
- A3 = mean of HellaSwag, PIQA and ARC-Easy.
- A6 adds ARC-Challenge, Winogrande and MMLU.
- All task numbers are on validation splits.
- Perplexity is on the validation splits of wikitext2 and C4.
- OWL rows are the mean of 3 seeds. The WaterSIC row at 1.77 bpw on Llama is the mean of 3 fine-tuning seeds; all other WaterSIC rows are 1 seed.

### 1.1 About 1.75 bpw (WaterSIC in its paper configuration + fine-tuning)

| Model | Method | bytes | bpw | quantization time | wt2 PPL | C4 PPL | A3 | A6 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Llama-3.2-1B | bf16 | - | 16 | - | 10.05 | 14.02 | .6607 | .5467 |
| | WaterSIC + FT | 215,326,115 | 1.7703 | 20.3 h | 15.18 | 39.6 | .4918 | .4169 |
| | **OWL** | 215,108,782 | 1.7685 | 54-56 min | 14.2 | 27.7 | **.5218** | **.4409** |
| Qwen3-1.7B | bf16 | - | 16 | - | 17.71 | 22.40 | .6585 | .5978 |
| | WaterSIC + FT | 308,273,303 | 1.7500 | ~24 h | 18.42 | 40.94 | .5002 | .4398 |
| | **OWL** | 307,962,721 | 1.7482 | 52-54 min | 18.07 | 31.7 | **.5744** | **.5003** |

### 1.2 About 1.0 bpw (WaterSIC with 128 calibration windows + fine-tuning)

At 1 bit, the paper configuration of WaterSIC takes about 17 h per model and was not run. The baseline below uses 128 calibration windows.

| Model | Method | bytes | bpw | quantization time | wt2 PPL | C4 PPL | A3 | A6 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Llama-3.2-1B | WaterSIC-128 + FT (4 epochs) | 120,266,407 | 0.9887 | 2.1 h + 2.7 h FT | 37.28 | 187.5 | .3781 | .3589 |
| | **OWL** | 119,690,126 | 0.9840 | 54-55 min | 28.4-29.0 | 91-93 | **.4044** | **.3650** |
| Qwen3-1.7B | WaterSIC-128 + FT (1 epoch) | 175,735,973 | 0.9976 | 2.6 h + 0.9 h FT | 33.38 | 131.5 | .3851 | .3607 |
| | **OWL** | 173,345,037 | 0.9840 | 54-55 min | 25.6-25.7 | 67-69 | **.4191** | **.3797** |

### 1.3 Paired tests

Paired per-item tests (z), OWL minus WaterSIC:

| Comparison | A3 diff | z | A6 diff | z |
|---|---:|---:|---:|---:|
| Llama, 1.77 bpw | +.030 | 5.2 | +.024 | 5.0 |
| Qwen, 1.75 bpw | +.074 | 11.3 | +.061 | 10.6 |
| Llama, ~1.0 bpw | +.026 | 3.7 | +.006 | 1.0 (tie) |
| Qwen, ~1.0 bpw | +.034 | 5.6 | +.019 | 3.5 |

Controls:
- **WaterSIC's integers with OWL's tuning stage** score between the two (Llama 1.77 bpw: A3 .4978). Of the two stages, OWL's gain sits in the integers, not in the tuning.
- **One water level with Fisher weights vs equal rate per matrix**, same tuning: validation KL 21-24 % lower, and A3 +.018 to +.027 on both models.

Compute:
- **Quantization.** OWL takes under 1 h end to end on one 24 GB slice: 3147-3372 s for statistics, quantization and tuning. WaterSIC takes 20-24 h in its paper configuration.
- **Inference.** OWL has no kernel. It is decoded to a dense model before inference, so its inference speed and memory are those of the dense model.

---

## 2. LLMs, STAIR-D (with kernel)

### 2.1 Accuracy

The baseline is WaterSIC in its paper configuration + fine-tuning, at about 1 bpw. Scores are A3 on validation splits, paired test.

| Model | STAIR-D bytes (0.985 bpw) | WaterSIC bytes | A3 diff | z | Verdict |
|---|---:|---:|---:|---:|---|
| Qwen3-1.7B | 173,518,352 | 174,224,009 | +.0131 | 2.35 | win (3 seeds vs 3) |
| Llama-3.2-1B | 119,810,240 | 120,721,797 | +.0023 | 0.34 | tie (3 seeds vs 1) |

Notes:
- The price of executability: compared with OWL at the same size, STAIR-D loses .013-.016 A3.
- Quantization takes 3283-3318 s per model. WaterSIC takes 8.9 h (Llama) and 14.6 h (Qwen), plus fine-tuning.

### 2.2 Speed

Kernels compared:
- Marlin 4-bit;
- GemLite 1-, 2- and 4-bit, at both default and maximum autotune;
- dense bf16;
- stacked QKV and gate/up variants of each.

How the timing was done:
- Every unit is captured as a CUDA graph.
- All units are interleaved in one process.
- Each configuration ran twice.
- A ratio within ±3 % counts as a tie.

#### Linear layers at 1-16 tokens (46 SMs, our native layout)

| T | Llama: best competitor (ms) | Llama: STAIR-D (ms) | ratio | Qwen: best competitor (ms) | Qwen: STAIR-D (ms) | ratio |
|---:|---|---:|---:|---|---:|---:|
| 1 | GemLite 1-bit 0.882 | 0.776 | 0.88 | GemLite 1-bit 1.437 | 1.246 | 0.87 |
| 2 | GemLite 1-bit 1.480 | 0.819 | 0.55 | GemLite 2-bit 2.262 | 1.312 | 0.58 |
| 4 | Marlin 4-bit 1.522 | 0.900 | 0.59 | Marlin 4-bit 2.285 | 1.481 | 0.64 |
| 8 | Marlin 4-bit 1.528 | 0.979 | 0.64 | Marlin 4-bit 2.274 | 1.510 | 0.66 |
| 16 | Marlin 4-bit 1.547 | 1.210 | 0.78 | Marlin 4-bit 2.299 | 1.840 | 0.80 |

#### One generation step with a KV cache, whole decoder (46 SMs)

| Model | context | STAIR-D (ms) | best competitor (ms) | ratio |
|---|---:|---:|---|---:|
| Llama-3.2-1B | 64 | 1.868 | GemLite 1-bit 2.024 | 0.92 |
| | 512 | 1.928 | GemLite 1-bit 2.092 | 0.92 |
| | 4096 | 2.266 | GemLite 1-bit 2.430 | 0.93 |
| Qwen3-1.7B | 64 | 3.990 | GemLite 1-bit 4.190 | 0.95 |
| | 512 | 4.134 | GemLite 1-bit 4.333 | 0.95 |
| | 4096 | 5.240 | GemLite 1-bit 5.434 | 0.96 |

STAIR-D wins at every context from 64 to 4096 tokens on both models. It also wins against GemLite at maximum autotune (7-9 % faster on Llama, 3-5 % on Qwen).

On 94 SMs, with an L2 access-policy window given to every kernel, there is no loss at any context:
- STAIR-D is 2-15 % faster on both models.
- 7 of the 14 cells are wins and the rest are ties.

Without that window, Llama loses by 3-9 % at contexts up to 1024 tokens on 94 SMs.

#### Prefill, whole decoder forward (46 SMs, 30 token counts from 5 to 2048)

Win / tie / loss counts:

| Model | vs best competitor | vs same memory class (GemLite 1-2 bit) |
|---|---|---|
| Llama-3.2-1B | 9 / 9 / 12 | 29 / 1 / 0 |
| Qwen3-1.7B | 11 / 7 / 12 | 29 / 0 / 1 |

Where it wins and loses:
- **Wins** come at 5-24 tokens and at prompts that fill their last 128-token tile: 5-10 % faster at 1024 and 2048 tokens.
- **Losses** come at most counts between 33 and 300 tokens (3-25 %, mostly against Marlin 4-bit), and at 129 tokens (25-34 %).
- **Cause:** the prefill kernel makes one pass over the weights per started 128-token tile.

#### Memory and first-call cost

- **Memory:** weight tensors on the GPU are 1.016-1.03 × the file size.
- **Plan building:** the first call at a new token count builds a launch plan on the host. That takes 4-24 ms after a one-time warm-up of 12-19 s at load. Marlin and GemLite have no such step.

---

## 3. VLA: VLA-Adapter (LIBERO-Spatial-Pro, Qwen2.5-0.5B language model)

### 3.1 Setup

- **What is quantized:** the 168 linear matrices of the language model (357.8 M weights, 24 % of the model's bytes). Vision encoders, projector, action head, embeddings and norms stay as released.
- **Calibration:** the action-chunk MSE against the frozen full-precision model, on frames from the training demonstrations. No demonstration action labels are used.
- **Protocol:** LIBERO-Spatial, 10 tasks × 50 trials = 500 episodes, seed 7, bf16, rendering on the CPU.

No other quantized VLA was run. The comparison is against the released model and against the same dense weights run through our forward.

### 3.2 Combined table

Time columns give 46 SMs / 94 SMs. The LM column is the language-model portion alone.

| Arm | LM bits/weight | Success (of 500) | Control step (ms) | LM (ms) | Peak GPU memory (MiB) |
|---|---:|---|---:|---:|---:|
| Released, bf16 | 16 | 494 (98.8 %; published 99.6 %) | 65.37 / 54.34 | 18.33 / 10.80 | 3,637 |
| Released, fp16 | 16 | not run | 74.62 / 54.20 | 22.83 / 11.94 | 3,652 |
| Released, fp32 | 32 | not run | 187.44 / 116.86 | 73.66 / 33.75 | 6,251 |
| OWL, no kernel (2 calibration seeds) | 0.984 | 484, 484 | same as released bf16 | same as released bf16 | same as released bf16 |
| STAIR-D, no kernel (2 seeds) | 0.985 | 486, 482 | same as released bf16 | same as released bf16 | same as released bf16 |
| Dense bf16, our forward | 16 | 486 | 56.01 / 45.86 | 9.06 / 5.11 | 2,992 / 2,957 |
| Dense fp16, our forward | 16 | not run | 59.10 / 45.87 | 12.15 / 5.75 | - |
| STAIR-D + kernel | 0.985 | 489, 490 (seed 1 file: 486) | 55.05 / 45.91 | 8.09 / 4.76 | 2,309 |
| STAIR-D + kernel, bit-repeatable | 0.985 | 487, 487 | 55.37 / 45.82 | 8.54 / 5.26 | 2,314 / 2,325 |

### 3.3 Findings

Success:
- One bit in the language model costs about 2 points of success. That is 8-12 episodes, significant in 3 of 4 runs (Fisher exact p .004-.077).
- OWL and STAIR-D are not distinguishable (p .79-.82).
- With the kernel, success is 489-490, which is not significantly different from the no-kernel file.

Model size and quantization time:
- The whole model goes from 16.0 to 12.35 bits per parameter.
- Quantization takes 52 min per variant (OWL 3140 s, STAIR-D 3087 s).

Speed and memory:
- **Against the released model (kernel vs bf16):**
  - control step 0.84× on both slice types;
  - language portion 0.44×;
  - peak memory 0.63×.
- **Against fp16 and fp32 (control step):** 0.74 / 0.85× vs fp16 and 0.29 / 0.39× vs fp32.
- **Against the same dense weights in our forward:**
  - language portion 0.89 / 0.93× (a win);
  - control step 0.98 / 1.00× (a tie).
- **Where the gain comes from:** most of the gain over the released model comes from the forward itself: no unused logits, one CUDA graph and fused launches. Those help dense weights equally. The kernel's own share is 0.94 ms (46 SMs) and 0.33 ms (94 SMs) of the language-model time.
- **Bit-repeatability:** the default kernel adds three or more fp32 partial sums per cell in arrival order, so it is not bit-repeatable. The repeatable variant caps this at two addends per cell. It costs +5 % (46 SMs) and +10 % (94 SMs) on the language portion and leaves the control step unchanged.

---

## 4. Limits

- **Validation splits only.** All LLM task numbers are on validation splits. Several WaterSIC baselines have one fine-tuning seed.
- **No 1-bit comparison with WaterSIC's paper configuration for OWL.** At about 1 bit, OWL is compared with a 128-window WaterSIC, not the paper configuration (that run takes about 17 h per model).
- **STAIR-D's LLM accuracy win holds on one model.** It wins on Qwen3-1.7B and ties on Llama-3.2-1B. A held-out confirmation test was not run.
- **Prefill is not faster in general.** STAIR-D loses to Marlin 4-bit at most prompt lengths between 33 and 300 tokens.
- **The VLA results cover a single setting.** They are one suite (LIBERO-Spatial), one model and one protocol, with no other quantized VLA as a baseline.
