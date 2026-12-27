# Changelog

All notable changes to Spyx are documented here. This project adheres to
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Fixed

- **`spyx.nir.from_nir`** raises `NotImplementedError` for what it cannot import
  (for example `nir.Scale`, `nir.Delay`, a partial `nir.Flatten`, a non-zero
  `v_leak` or `v_reset`) instead of leaving it out of the model. The bias of a
  recurrent weight, which was dropped, is added to the `nir.Affine` before the
  neuron. A flat recurrent `nir.IF` is imported as `RIF`.

## [1.1.0] — 2026-12-27

Correctness fixes, several of which change numerical results or exported files;
read the entries for the parts of Spyx that you use before you upgrade.

### Changed

- **`spyx.nir.to_nir`** raises `NotImplementedError` for a layer it cannot map
  to a NIR node (for example `LI` or `ALIF`) instead of printing a warning and
  skipping it. A skipped layer left its predecessor wired straight to the next
  node, so the exported graph described a different network.
  `ActivityRegularization` and `nnx.Dropout`, which do nothing at inference, are
  still left out.
- **`spyx.axn.custom()`** without arguments is now a straight-through estimator,
  as documented: the gradient passes through unchanged. It was multiplied by the
  input `x`, so it was zero at the threshold, negative below it and unbounded far
  from it. Calls that pass `bwd` are unchanged.
- **`spyx.nir.from_nir`** raises `ValueError` for a graph that is not a single
  chain from `input` to `output`. Depending on the order of the edges it looped
  forever with growing memory, or dropped the extra edges and imported a different
  network.
- **`jax` is capped below 0.12.2**, which current flax releases (up to 0.12.12)
  cannot import, so that `pip install spyx` works again.

### Fixed

- **`spyx.data.angle_code` / `AngleCode`** split `[min_val, max_val]` into
  `neuron_count` equal-width bins. They used `neuron_count` edges over the
  range, so the last channel only fired at `x == max_val` (with 4 channels,
  values in `[0, 1)` landed in 3 channels only). Values away from `min_val`
  and `max_val` can map to a different channel than before.
- **`spyx.nir.to_nir`** exports `nnx.Conv` `kernel_dilation` and
  `feature_group_count` (grouped kernels as the equivalent dense kernel, which
  nir 1.0.7 can type-check), and writes strided `SAME` padding as explicit pad
  amounts. They were exported as `dilation=1`, `groups=1` and a stride-less
  `'same'`. Padding that NIR's symmetric pads cannot reproduce now raises
  `NotImplementedError`. `from_nir` imports the dilation.
- **`spyx.nir.to_nir`** writes input gains that match Spyx's `V = beta * V + x`
  under a forward-Euler step: `r = tau / dt` for leaky neurons, `r = 1 / dt` for
  `IF` / `RIF`, and `w_in = tau_syn / dt` for `CuBaLIF` / `RCuBaLIF`. `r` was
  `beta` (or 1), so other NIR tools ran exported neurons with far too little
  input. (Simulators that update current and membrane at once still run the
  current-based neurons one step late.) Spyx round trips are unchanged; **re-export graphs made for other
  tools**.
- **`spyx.data.GrainLoader`** (and so `train_epoch()` / `test_epoch()` of the
  loaders) stops after one pass over the dataset. It repeated the dataset
  forever, so `for batch in dl.train_epoch()` and `spyx.optimize.fit` never left
  the first epoch. With `shuffle=True` each pass now has its own order.
- **`spyx.nir.to_nir`** connects the input of a recurrent subgraph (`RIF`,
  `RLIF`, `RCuBaLIF`) to the neuron. It was connected to `w_rec`, which described
  `W_rec (x + s)` instead of `x + W_rec s`. Spyx round trips are unchanged;
  **re-export recurrent graphs made for other tools**.
- **`spyx.quant.quantize`** leaves the recurrent weights of `RIF`, `RLIF` and
  `RCuBaLIF` in fp32, as documented. Depending on what had been traced before,
  `mode="ptq"` raised `TraceContextError`, and `mode="qat"` quantized them and
  also changed the output of unquantized models with the same shapes.
- **`spyx.phasor.spikes_to_phase`** decodes a spike at the centre of its time bin
  instead of the left edge, which shifted every phase by `-π / T` on average, once
  per stacked `SpikingPhasor`.
- **`spyx.data`** loaders work with their default `worker_count` in a plain script.
  Grain's worker processes raised `UnparsedFlagAccessError` unless the program had
  parsed absl flags. A script still needs an `if __name__ == "__main__":` guard.
- **`spyx.experimental`**: the gradient of `packed_quant_dense` works inside
  `lax.scan`, `jax.jit` and `jax.checkpoint`; `bits` must be a static integer.
- **`spyx.experimental`**: `spyx.quant.quantize` leaves `TernaryLinear` and
  `ShiftAddLinear`, whose weights are already quantized, as they are. It raised
  `TraceContextError` or changed the output of unquantized models.
- **Docs**: the surrogates in `spyx.axn` have the shape of a noise density but not
  its scale. The peak and area of each one are now documented and tested; the
  surrogates themselves, `arctan` included, are unchanged. The surrogate comparison
  tutorial was run again with the corrected straight-through estimator, which does
  learn, but more slowly than the others.

## [1.0.0] — 2026-07-06

The **modernization release** and Spyx's first stable major: Spyx moves from
DeepMind Haiku to **Flax NNX** and gains state-space, phasor, and quantization
modules. This is a **breaking release** — see the
[Haiku→NNX migration guide](docs/how-to/migrate-haiku-to-nnx.md).

### Changed (breaking)

- **Neural-network backend is now Flax NNX** instead of Haiku. Models are
  stateful `nnx.Module` objects; parameters live in the module, not an external
  pytree. `hk.transform` / `.init` / `.apply` are gone. Every layer takes an
  `rngs=` argument at construction.
- **Neuron models** (`LIF`, `ALIF`, `CuBaLIF`, `LI`, `IF`, recurrent variants)
  reimplemented as `nnx.Module`. `__call__(x, V) -> (spikes, V)`;
  `initial_state(batch)` replaces Haiku's `initial_state`.
- **`spyx.nn.Sequential` + `spyx.nn.run`** replace `hk.DeepRNN` +
  `hk.dynamic_unroll` for stacking and time-unrolling. `run` is time-major
  `(T, B, C)`.
- **`spyx.loaders` removed**; use **`spyx.data`**, now built on **Google Grain**.
  Loaders are iterables of `State(obs, labels)` batches (was: return full
  arrays); constructor args are keyword-only; `obs` is bit-packed along time
  (`jnp.unpackbits` before use); `train_epoch()` no longer takes a PRNG key.
- **`spyx.nir`** rewritten to walk NNX modules. `from_nir` is now run-and-return:
  `from_nir(graph, input_data, dt=1, return_all_states=False) -> (model, outputs)`
  (was `from_nir(graph, dt, rngs) -> model`). It reconstructs the model and runs
  it over the time axis of `input_data`; `return_all_states=True` also returns
  per-timestep neuron states (membrane traces).
- **Mixed precision** via `jmp` removed; pass `dtype=` / `param_dtype=` to layers.
- **Python support** is now `>=3.11, <3.15` (was `>=3.10`); `flax>=0.12.7` (Python 3.14 fix) bumps the jax stack to 0.10.x.
- Dependencies: added `flax>=0.11`, `grain`; removed `dm-haiku`, `jmp`.

### Added

- **`spyx.ssm`** — state-space layers: `LRU`, `S5Diag` (HiPPO-init diagonal
  SSM), `Mamba` / `MambaBlock` (selective SSM), and `ChunkedSSM`.
- **`spyx.phasor`** — complex-valued phasor networks: `PhasorLinear`,
  `PhasorActivation`, `PhasorReadout`, `PhasorMLP`, and `SpikingPhasor` with
  phase↔spike conversion helpers.
- **`spyx.bench`** — benchmarking harness: `benchmark`, `compare`, and
  `format_table` report median latency, throughput, peak memory, XLA-cost-model
  FLOPs/MFU, and a `spike_rate` energy proxy.
- **`spyx.quant`** — int8/int4 and BitNet-ternary quantization via a
  [qwix](https://github.com/google/qwix) wrapper (`spyx[quant]` extra). Adds
  `spiking_feedforward_rules` (weight-only int8 that is **lossless on binary
  activations** — spikes are already on the integer grid) and
  `binary_activation_error` (a qwix-free proof/check of that property).
- **`spyx.experimental`** — a research-stage namespace with an **unstable API**
  (may change without a deprecation cycle). Import these from `spyx.experimental`:
  - `PSU_LIF` — reset-free parallel spiking neuron (`V_t = clip(beta)·V_{t-1} +
    x_t`), scored either stepwise or, via `parallel(x)`, with a
    `jax.lax.associative_scan` in `O(log T)` depth.
  - `ResonateFire` — reset-free complex resonate-and-fire neuron (a damped
    oscillator); the complex sibling of `PSU_LIF`.
  - `raven` — `RavenRSM` (Routing Slot Memories: sparse-routed slot memory) and
    the spiking sibling `SpikingSlotMemory`, after Raven (Afzal, Bick, Xing,
    Cevher, Gu 2026).
  - `compress` — `packed_spike_dense`, a `custom_vjp` matmul that stores its
    backward residual bit-packed for memory-efficient BPTT, plus pack/unpack
    helpers.
  - `stochastic` — `SPSN`, stochastic-associative neurons, and Bernoulli-spiking
    activations (formerly the top-level `spyx.experimental` module).
- **`spyx.optimize`** — high-level training loop: `fit`, `make_train_step`,
  `make_eval_step`.
- **`spyx.data`** — latency (time-to-first-spike) encoding; on-device SHD
  prestaging; configurable Grain `worker_count`.
- Latency encoding, expanded `spyx.fn` losses/metrics, and shape-checked traces.
- `spyx.nn.Flatten` — a stateless flatten layer for use in `Sequential` and NIR
  graphs (`flax.nnx` has no built-in flatten).
- Diátaxis-structured docs (tutorials / how-to / reference / explanation), a
  Haiku→NNX migration guide, new SSM & phasor tutorial notebooks.
- Tooling: `uv` + `ruff` CI, `ty` static type checking (`uv run ty check`), and
  `scripts/check_install.py` end-to-end smoke check.

### Fixed

- `spyx.quant` rules matched nothing on NNX models — qwix's `module_path` regex
  is checked against the NNX attribute path, so `.*Linear.*` never matched and
  `quantize()` was a silent no-op. Rules now select dense/conv work by op
  (`dot_general` / `conv_general_dilated`).
- NIR export was broken for several layer types (untested before): `IF`
  (`r=1` int vs. array), `Flatten` (referenced the non-existent `nnx.Flatten`;
  malformed node), and `Conv2d` (missing `input_shape`, `padding="SAME"`).
  All fixed, and `nnx.Conv` / `spyx.nn.SumPool` now round-trip — including
  **spiking convolutions** (a neuron over the spatial feature map) and full
  SCNNs — via a channels-first↔channels-last neuron-shape bridge. Covered by
  numerical round-trip tests.
- `spyx.nn.sum_pool` ignored `channel_axis` when given a tuple window (it always
  pooled the trailing axes), so channels-last `SumPool` pooled the channel
  dimension. Now respects `channel_axis` for both int and sequence windows.
- SHD prestaging: "Too many open files" and empty-frame issues; a tonic `HSD`
  monkey-patch drops non-finite event timestamps.
- Phasor weights stored as a real/imag pair so Optax converges.

### Migration

Existing Haiku-based training scripts require changes. Start with the
[migration guide](docs/how-to/migrate-haiku-to-nnx.md); the short version is:
instantiate modules directly with `rngs=`, train with
`nnx.Optimizer(model, tx, wrt=nnx.Param)` + `optimizer.update(model, grads)`,
and swap `spyx.loaders` for iterated `spyx.data` loaders.

## [0.1.20] and earlier

Haiku-based releases. See the git history prior to the modernization merge.
