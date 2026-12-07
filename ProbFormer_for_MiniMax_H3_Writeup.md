# Implementing & Optimizing ProbFormer (`arXiv:2612.05810v1`) for MiniMax H3 in ComfyUI

*Technical write-up covering what we learned from reading the ProbFormer white paper, profiling MiniMax H3's real quantized activations on an H100, hitting (and fixing) several non-obvious mathematical and ComfyUI systems surprises, and building the standalone `ComfyUI-H3-ProbFormer` node pack.*

---

## 1. What ProbFormer Actually Does (In Plain English)

Modern Diffusion / Flow-Matching Transformers (DiTs) predict a single deterministic clean estimate $\hat{x}_0$ (or velocity $v$) at every denoising step. In practice, early high-noise steps suffer from two well-known failure modes:

1. **Local uncertainty errors**: Specific spatio-temporal patches — complex object interactions, pouring liquids, hands, fine text, overlapping limbs, or fast silhouette transitions — remain ambiguous while the rest of the frame is already settled. Standard sampling treats every patch identically and commits early to whatever blurred compromise the model outputs.
2. **Trajectory / layout lock-in**: Strong conditioning (text, keyframes, or reference images) can trap the early denoising trajectory in a rigid composition or static motion pattern even across re-renders, while simply changing the main random seed also throws away lighting, framing, and subject identity.

**ProbFormer (`arXiv:2612.05810v1`)** addresses both problems **training-free at inference time** by estimating **per-token predictive uncertainty** (variance) of the DiT itself:

- Given a noisy latent $x_t$ and its current clean estimate $\hat{x}_0$, re-noise $\hat{x}_0$ with $K$ independent noise draws to form $K$ nearby candidate latents at the same noise level $\sigma_t$.
- Estimate the variance across those candidates as they flow through the DiT:
  - **Monte Carlo (exact)**: Run all $K$ candidates through the network and measure output variance directly.
  - **Analytical Propagation (ProbFormer's core trick)**: Run $K$ candidates only through a short prefix of the network (first $\beta$ fraction of blocks, e.g., $b = \lfloor \beta L \rfloor$), compute the diagonal token variance $u_b$ at block $b$, and propagate $(\mu, u)$ through the remaining blocks in a **single forward pass** using first-order variance propagation through RMSNorm, linear layers ($W^2$), self-attention, SwiGLU, and AdaLN gates.
- Once you know **where** the model is uncertain, ProbFormer enables two inference-time algorithms:
  1. **Targeted Refinement**: Select the top-$\rho$ fraction (e.g., 25%) of highest-uncertainty spatio-temporal patches as a mask $M$, and apply a clean-prediction correction (and optional variance-preserving noise refresh) **only on $M$**, leaving confident regions completely untouched.
  2. **Uncertainty-Guided Diversification**: At a mid-depth DiT block $d$ (e.g., block 25 of 50) during early steps, inject an uncertainty-scaled perturbation $\Delta h_d = \alpha \sqrt{u_d} \odot \varepsilon$ into target visual tokens (never touching text or reference conditioning tokens). Because $\sqrt{u_d}$ is large only where the model itself is undecided, the generation explores genuinely different motion paths, layouts, or framing without collapsing coherent structure.

---

## 2. Why MiniMax H3 Is Not a Textbook DiT

When we moved from the paper's equations to ComfyUI's actual MiniMax H3 implementation (`Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors`, ComfyUI v0.45.2), profiling real weights and activations immediately surfaced four H3-specific architectural details you have to get right:

1. **50-Block Packed Joint Audio-Video Transformer**:
   - Hidden size `3072`, `24` attention heads × `128` head_dim, split-half partial 3D RoPE, QK-RMSNorm, SwiGLU MLP, and segment-specific AdaLN modulation.
   - Text tokens, reference images/videos, target video patches (`2×2` spatial patchification), and stereo audio tokens are concatenated into one packed sequence (`S` ranges from `~1,500` on 1 MP stills to `~10,300+` on 22-frame ref2va clips and `30,000+` on 5-second clips).
2. **Real INT8 Quantization (`TensorWiseINT8Layout` with `convrot_groupsize=256`)**:
   - Every linear layer in the Singularity v1.3 INT8 checkpoint uses `convrot` group-256 rotation (not plain Sylvester Hadamard). Calling ComfyUI's `weight.dequantize()` on-device reproduces the live quantized forward output to `rel_err = 9.8e-3` and lets analytical variance layers compute $F.\text{linear}(u, W^2)$ in BF16 cuBLAS while respecting LoRAs and dynamic weight functions.
   - *Subtle trap*: Under ComfyUI `NORMAL_VRAM` / CPU offloading, calling `.dequantize()` on a CPU-resident `QuantizedTensor` crashes; weights must be moved to the target CUDA device *before* `.dequantize()`.
3. **SwiGLU Gating Order**:
   - First-order SwiGLU variance depends asymmetrically on which half of `fc1`'s output goes into $\text{SiLU}(\cdot)$ vs the linear branch. Profiling live H3 blocks confirmed `silu(c1) * c2` (`first_is_gate = True`, relative error `7.0e-3` vs `0.93` for the swapped order).
4. **Dual-Sigma Audio-Video Algebra (`ModelSamplingAV`)**:
   - MiniMax H3 denoises video and audio on different shifted schedules (`shift_v = 12.0`, `shift_a = 3.0`, `audio_scale = 4.0`). ComfyUI's sampler carries audio latents scaled by $\sigma_v / \sigma_a$ so a single outer ODE/SDE solver can step both streams jointly.
   - To re-noise audio candidates or update audio latents without desynchronizing them from video, you must convert carried audio back to native audio space via `carry = sigma_a / sigma_v` and use the exact identity `denoised_a = audio_scale * x0_a_native`.

---

## 3. Surprise #1: Block-49 Attention-Term-2 Blowup (`195×`) & the Slim 2-Dot Triton Fix

This was the single biggest empirical surprise of the project.

In full analytical attention variance propagation, the output variance of attention $\text{OV}_i$ has two terms:
- **Term 1 (Value variance)**: $\sum_j A_{ij}^2 \, u_{V,j}$
- **Term 2 (Score / QK variance)**: variance contributed by uncertainty in the attention logits $S_{ij} = \frac{Q_i \cdot K_j}{\sqrt{d}}$ propagating through softmax into $A_{ij}$.

Even after writing a **sink-safe 1-pass online-softmax Triton kernel** that kept Term 1 and Term 2 strictly separate (preventing the $O(1)+O(1)-O(2)$ floating-point cancellation you get around sharp attention sinks — verified to `0.16–0.36%` relative error vs FP32 eager PyTorch), **evaluating it on real 50-block MiniMax H3 activations produced a nasty shock**:

- On real H3 activations, late-layer hidden norms reach `~6.5e7` and `q_norm.weight` reaches values up to `33.75`.
- Because diagonal variance propagation ignores negative cross-token correlations inside softmax, **Attention Term 2 exploded by `195×` on Block 49 alone**.
- That single late-layer spike drowned out the spatial uncertainty signal, collapsing the Spearman rank correlation against 50-block Monte Carlo ground truth (`K = 12–16`) to **`-0.03`** (essentially salt-and-pepper noise!).

### The Fix: Slim 2-Dot Value-Variance + VSA Top-K + Cond-Skip
When we dropped Term 2 (`t2_weight = 0.0`, keeping **Value-Variance** $\text{OV}_i = \sum_j A_{ij}^2 u_{V,j}$) and added three H3-specific optimizations:
1. **Block-49 gain dropped from `195×` down to `0.10×`**, and Spearman correlation vs true 50-block MC jumped from **`-0.03` to `+0.46–+0.51`** (with per-frame `3×3` spatial smoothing).
2. **Massive speedup**: Dropping Term 2 skips computing `uQ`, `uK`, `q_norm` variance, `k_norm` variance, `RoPE` variance, and **2/3 of `qkv_proj`**, and cuts the Triton kernel from **7 Tensor Core matmuls per KV tile down to 2** (`rel_err = 2.0e-4` vs FP32 eager).
3. **VSA Block-Sparse Top-K + Cond-Skip**: Pooling `Q` and `K` into 64-token coarse blocks and attending only to the top `15%` KV blocks (`vsa_top_p = 0.15`), while skipping variance propagation on conditioning tokens (`Cond-Skip`, supporting rectangular $S_q \le S_k$), makes analytical attention variance scale **sub-quadratically** at long sequence lengths.
4. **Per-block 1-homogeneity normalization + `log_scale`**: Normalizing `u` by its video-token mean at every block and accumulating `log_scale` prevents BF16/FP32 overflow/underflow across 50 deep layers while preserving exact physical variance magnitude when needed for mid-depth diversification.

---

## 4. Surprise #2: Why `Var(x0_hat)` Exact MC Beats Analytical Propagation for Most Refinement Runs

Benchmarking analytical propagation head-to-head against native Monte Carlo on an H100 revealed a second crucial insight:

### A. Measure `Var(x0_hat_k)`, NOT `Var(v_k)`
In rectified flow ($x_t = (1-\sigma)x_0 + \sigma\varepsilon$, velocity $v = \varepsilon - x_0$), if you measure the variance of the model's raw velocity predictions $v_k$ across $K$ re-noised candidates, the independent noise $\varepsilon_k$ injects a constant **`+1.0` variance floor** on every pixel — masking the real structural uncertainty at high $\sigma$. Measuring the variance of the **clean prediction** $\text{Var}(\hat{x}_{0,k})$ strips away that floor completely. With just **`K = 3`** candidates, `exact_mc` reaches **`Spearman = 0.79–0.96`** against `K = 16` ground truth.

### B. Zero-Waste Proposal Reuse
Standard Targeted Refinement runs $K$ candidates to build the uncertainty mask $M$, then runs *another* re-noised forward pass to get the correction proposal $p_i$, and *another* forward pass to step forward. By noticing that:
1. In rectified flow, updating $\hat{x}_{0,\text{eff}} = \hat{x}_0 + s \cdot M \cdot (p_i - \hat{x}_0)$ and optionally rotating the residual noise on $M$ via variance-preserving **SLERP** ($\cos\theta\,\varepsilon + \sin\theta\,\varepsilon_{\text{new}}$, preserving exact $\mathcal{N}(0, I)$ marginals) lets the outer sampler step cleanly **without an extra post-update NFE**, and
2. Candidate `k = 0` (`proposal_mode="first"`) — or the Rao-Blackwellized mean (`"mean"`) — is *already* an independent re-noised clean prediction at $\sigma_t$, so reusing it eliminates the separate correction NFE too!

### C. Speed & VRAM Crossover Point
Because MiniMax H3's native forward pass runs fused **INT8 + convrot + FlashAttention-3**, while analytical propagation must dequantize weights and run a Python block loop with FP32 variance buffers:

| Regime | Winner | Why |
| :--- | :--- | :--- |
| **Targeted Refinement** at `S = 1k–12k` tokens (stills up to ~10 MP, short/medium clips) | **`exact_mc`** (`K=3`, `mask_reuse=1..2`, `proposal="first"`) | **Faster**, **`Spearman 0.80–0.96`** (vs `~0.50`), **`+0.00–0.02 GB` extra VRAM** (vs `+2–7 GB`), 100% LoRA / quantized-op native |
| **Targeted Refinement** at very long sequences (`S ≥ 15k–20k` tokens) | **`analytic`** (Slim 2-Dot V-Only Triton VSA-15) | Sub-quadratic VSA Top-K scales far better than $K$ dense attention passes when attention dominates compute |
| **Diversification** on video (`b=5 → d=25`) | **`analytic`** (`beta=0.10`, `div_block=25`) | Propagates only 21 blocks (less than half the DiT) with Slim V-only Triton → only **`+21.6%` sampling overhead** on 22f video |
| **Diversification** on 1-frame stills (`S ≈ 1k`) | **`exact_mc`** (`diversify_mc`) | Only **`+17.8%` overhead** (`3.1s` vs `2.6s` at 1 MP) and `+0.2 GB` VRAM |

---

## 5. Production ComfyUI Engineering Lessons (The Hard-Won Bugs)

Getting ProbFormer from a standalone research script into a rock-solid ComfyUI custom node exposed three systems-level pitfalls that are easy to miss in isolated tests:

1. **Never split `base_sampler_fn` across steps (breaks `er_sde` and `res_multistep`)**:
   - Our first prototype stepped `base_sampler_fn` one segment at a time around refined steps. On stochastic samplers like `er_sde`, restarting the sampler resets its Brownian tree RNG, causing visible drift even in **unmasked** regions; on `res_multistep`, it wipes multistep history.
   - **Fix**: Wrap `model_fn` in a single unbroken `_ModelFnProxy` (forwarding `.inner_model` etc.), mutate `x_in` in-place to the refined latent, return `denoised_eff`, and wrap all auxiliary passes in `torch.random.fork_rng(devices=[device])`. Result: unmasked regions stay bit-clean, `er_sde` / `res_multistep` / `dpmpp_2m` / `euler` history stays intact, and native ComfyUI progress bars work normally.
2. **Latent Feathering & `denoise_mask` Protection**:
   - Raw `2×2` patch binary masks correspond to `32×32 px` blocks in pixel space, which can produce subtle edges if `strength` or `noise_mix` is high. Adding separable 2D Gaussian feathering (`feather = 0.5` in latent space) removes patch seams completely.
   - Multiplying uncertainty masks by ComfyUI's `denoise_mask` / `audio_denoise_mask` guarantees that pinned frames from `MiniMaxH3AddGuide`, start/end keyframes, and video-extension overlaps are never altered.
3. **ComfyUI v0.45.2 `DynamicVRAM` (`comfy-aimdo`) + `malloc_graph` Pool Isolation**:
   - When running inside the real ComfyUI server (`main.py` with `cudaMallocAsync` + `DynamicVRAM`), `MiniMaxH3Model.forward` wraps `_forward` inside `comfy.model_prefetch.malloc_graph_begin() .. malloc_graph_end()`, which swaps PyTorch into a private allocation-graph memory pool.
   - Intercepting `dit._forward` (inside `malloc_graph`) or registering PyTorch forward hooks (`_inject_hook` / `_cap_anchor`) while `malloc_graph` is active mixes tensors across pools and triggers a fatal `CUDA_ERROR_INVALID_VALUE` in `cuMemFreeAsync` (`SIGABRT`) on Step 1.
   - **Fix**: Capture conditioning on **`dit.forward`** (strictly *outside* `malloc_graph_begin/end`), disable `malloc_graph` via a scoped context manager **only** on the 3–4 hooked calls, and clear all cached tensor references in `finally:`. Live end-to-end `ComfyRunner` runs confirmed **`0` rogues**, **`0` graph breaks** on `exact_mc` refinement, and full native speed (`1.10s/it` video, `10.35it/s` still) on all remaining steps.

---

## 6. Combining Both Stages: The `div_refine` Preset (`mode="both"`)

Evaluating Diversification and Refinement independently showed that they solve **complementary** problems at **consecutive** noise levels:

- **Stage 1 — Early Diversification (`4–16%`, steps 1–3 of 25, `analytic` Slim V-only Triton, `α = 9.0`, `d = 25`)**: At high noise ($\sigma \approx 0.94\text{–}0.99$), global framing, camera trajectory, and layout are decided. Perturbing uncertain Block-25 tokens breaks conditioning lock-in and unlocks alternative motion/composition paths.
- **Stage 2 — Mid-Early Targeted Refinement (`16–32%`, steps 4–7 of 25, `exact_mc`, `K = 3`, `mask_reuse = 2`, `ρ = 0.25`, `feather = 0.5`)**: Immediately after Stage 1 commits to a trajectory, fine geometry, limbs, reflections, textures, and text crystallize. Running zero-waste Exact-MC refinement on the top-25% uncertain patches cleans up any transient softness left by Stage 1's perturbation and locks in crisp spatio-temporal detail.

Because Stage 1 uses fast Analytic Triton (only 3 steps) and Stage 2 uses zero-waste `exact_mc` with `mask_reuse = 2` (2 mask steps + 2 single-NFE reuse steps, running on 100% native `malloc_graph`), the combined **`div_refine`** preset costs **`~+48–49%` sampling time** — roughly the same compute budget as `balanced` refinement alone, while delivering **both** trajectory exploration and fine-detail sharpening in a single pass.

---

## 7. Measured H100 Benchmarks

All timings measured on 1× NVIDIA H100 SXM 80 GB running MiniMax H3 Singularity v1.3 INT8 (`25` steps, warm model):

| Workload | Preset | Sampling Time | Overhead vs Base | Peak VRAM |
| :--- | :--- | :---: | :---: | :---: |
| **1 MP Still** (`1024×1024`, Fizgig, `er_sde/simple`) | `off` (Base) | `2.6 s` | `0.0%` | `36.88 GB` |
| **1 MP Still** (`1024×1024`, Fizgig) | `diversify_mc` | `3.1 s` | `+17.8%` | `37.12 GB` |
| **1 MP Still** (`1024×1024`, Fizgig) | `fast` (`exact_mc`, `reuse=2`) | `3.5 s` | `+34.1%` | `36.88 GB` |
| **1 MP Still** (`1024×1024`, Fizgig) | `balanced` (`exact_mc`, `reuse=1`) | `4.1 s` | `+55.7%` | `36.88 GB` |
| **22f T2VA Video** (`928×544`, `res_multistep/beta`) | `off` / `balanced` | `7.4 s` / `10.9 s` | `+47.7%` | `37.17 GB` |
| **22f Ref2VA Video** (`544×928`, `S ≈ 10.3k`, `res_multistep/beta`) | `off` (Base) | `27.5 s` | `0.0%` | `37.87 GB` |
| **22f Ref2VA Video** (`544×928`, `S ≈ 10.3k`) | `diversify` (`analytic`, `α=10`, `d=25`) | `33.4 s` | `+21.6%` | `44.72 GB` |
| **22f Ref2VA Video** (`544×928`, `S ≈ 10.3k`) | `fast` (`exact_mc`, `K=3`, `reuse=2`) | `36.3 s` | `+31.9%` | `37.87 GB` |
| **22f Ref2VA Video** (`544×928`, `S ≈ 10.3k`) | `balanced` (`exact_mc`, `K=3`, `reuse=1`) | `41.1 s` | `+47.0%` | `37.89 GB` |
| **22f Ref2VA Video** (`544×928`, live `ComfyRunner` E2E) | `div_refine` (`both`/`hybrid`, `α=9`, `d=25`) | `~41 s` (warm) | `+49%` | `0 leaks` |

*(Note: On multi-stage pipelines that include Qwen3-VL-32B text encoding and video VAE encode/decode, a `+32–49%` sampling increase is typically only `+15–25%` in total wall-clock generation time.)*

---

## 8. Choosing the Right Preset (Quick Cheat Sheet)

Drop **`MiniMax H3 ProbFormer (Preset)`** between `KSamplerSelect` (or `SamplerLCM`) and `SamplerCustomAdvanced`:

- **Want both trajectory flexibility and sharper details in one click?** → **`div_refine`** *(recommended all-rounder; vary `div_seed` = `0, 101, 202, ...` on the same base seed to explore alternative motion/layout trajectories without losing subject identity).*
- **Happy with the overall composition and just want crisper details/text/physics at minimal cost (and 0 GB extra VRAM)?** → **`fast`** (`+32%`) or **`balanced`** (`+48%`).
- **Stubborn local artifacts (tricky hands, liquid splashes, complex overlaps) that need a stronger local re-roll?** → **`strong`** (adds `noise_mix = 0.35` variance-preserving SLERP noise refresh on the top-35% uncertain patches).
- **Only want to unstick a rigid composition or explore layout variations quickly?** → **`diversify`** (videos, `+22%`) or **`diversify_mc`** (1-frame stills / Windows / low VRAM, `+18%`).
- **Very long / high-res video clips (`S ≥ 15k` tokens)?** → **`analytic`** (Slim 2-Dot V-Only Triton VSA-15).

### Platform Compatibility Notes
- **ComfyUI**: Requires ComfyUI v0.45.2+ (official MiniMax H3 support). Zero extra `pip` packages needed.
- **Windows / Lower-VRAM GPUs**: All `exact_mc` presets (`fast`, `balanced`, `strong`, `diversify_mc`) require **no Triton** and add essentially **0 GB VRAM**. `analytic` / `diversify` / `div_refine` automatically use Triton when available and fall back to chunked FP32 PyTorch otherwise.

---

## Reference
- **ProbFormer**: *arXiv:2612.05810v1*
- **ComfyUI Pack**: `ComfyUI-H3-ProbFormer.zip` (extract into `ComfyUI/custom_nodes/` and restart ComfyUI; drag-and-drop workflows included in `ComfyUI-H3-ProbFormer/workflows/`).
