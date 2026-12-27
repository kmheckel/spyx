import jax
import jax.numpy as jnp
import nir
import numpy as np
import pytest
from flax import nnx

from spyx import nir as spyx_nir
from spyx import nn, phasor


def _roundtrip(original, input_shape, output_shape, x):
    """Export ``original`` to NIR, re-import + run it on ``x`` (time-major), and
    assert the imported model reproduces the original's output.

    Returns the imported model so callers can add parameter-level checks.
    """
    graph = spyx_nir.to_nir(original, {"input": input_shape}, {"output": output_shape})
    # from_nir builds *and runs* the model (run-and-return API).
    imported, out = spyx_nir.from_nir(graph, x, dt=1, rngs=nnx.Rngs(1))
    ref_out, _ = nn.run(original, x)
    assert jnp.allclose(ref_out, out, atol=1e-5)
    return imported, graph


def test_nir_export_import_lif():
    rngs = nnx.Rngs(0)
    original = nn.Sequential(
        nnx.Linear(10, 20, rngs=rngs), nn.LIF((20,), beta=0.8, rngs=rngs)
    )
    x = jax.random.normal(jax.random.PRNGKey(42), (7, 5, 10))  # (T, B, in)
    imported, _ = _roundtrip(original, (10,), (20,), x)

    assert jnp.allclose(original.layers[0].kernel[...], imported.layers[0].kernel[...])
    assert jnp.allclose(original.layers[1].beta[...], imported.layers[1].beta[...])


def test_nir_export_import_cubalif():
    rngs = nnx.Rngs(0)
    original = nn.Sequential(
        nnx.Linear(10, 15, use_bias=False, rngs=rngs),
        nn.CuBaLIF((15,), alpha=0.9, beta=0.7, rngs=rngs),
    )
    x = jax.random.normal(jax.random.PRNGKey(1), (7, 5, 10))
    imported, _ = _roundtrip(original, (10,), (15,), x)

    assert jnp.allclose(original.layers[1].alpha[...], imported.layers[1].alpha[...])
    assert jnp.allclose(original.layers[1].beta[...], imported.layers[1].beta[...])


def test_nir_export_import_rlif():
    rngs = nnx.Rngs(0)
    original = nn.Sequential(
        nnx.Linear(8, 12, use_bias=False, rngs=rngs),
        nn.RLIF((12,), beta=0.85, rngs=rngs),
    )
    x = jax.random.normal(jax.random.PRNGKey(2), (6, 4, 8))
    imported, _ = _roundtrip(original, (8,), (12,), x)

    assert jnp.allclose(
        original.layers[1].recurrent_w[...], imported.layers[1].recurrent_w[...]
    )
    assert jnp.allclose(original.layers[1].beta[...], imported.layers[1].beta[...])


def test_nir_export_import_rcubalif():
    rngs = nnx.Rngs(0)
    original = nn.Sequential(
        nnx.Linear(6, 6, use_bias=False, rngs=rngs),
        nn.RCuBaLIF((6,), alpha=0.95, beta=0.9, rngs=rngs),
    )
    x = jax.random.normal(jax.random.PRNGKey(3), (6, 4, 6))
    imported, _ = _roundtrip(original, (6,), (6,), x)

    assert jnp.allclose(
        original.layers[1].recurrent_w[...], imported.layers[1].recurrent_w[...]
    )
    assert jnp.allclose(original.layers[1].alpha[...], imported.layers[1].alpha[...])
    assert jnp.allclose(original.layers[1].beta[...], imported.layers[1].beta[...])


def test_nir_export_import_rif():
    """RIF exports its recurrent neuron as nir.IF; the RNN-subgraph parser must
    find an nir.IF (not only LIF/CubaLIF) or the whole RIF import path is dead.
    """
    rngs = nnx.Rngs(0)
    original = nn.Sequential(
        nnx.Linear(8, 10, use_bias=False, rngs=rngs),
        nn.RIF((10,), rngs=rngs),
    )
    x = jax.random.normal(jax.random.PRNGKey(11), (6, 4, 8))
    imported, _ = _roundtrip(original, (8,), (10,), x)

    assert isinstance(imported.layers[1], nn.RIF)
    assert jnp.allclose(
        original.layers[1].recurrent_w[...], imported.layers[1].recurrent_w[...]
    )


def test_nir_export_import_conv_valid_padding():
    """VALID-padding conv must shrink the spatial dims on export (the old code
    hardcoded SAME and kept them unchanged, mis-shaping every downstream layer).
    """
    rngs = nnx.Rngs(0)
    original = nn.Sequential(
        nnx.Conv(2, 4, (3, 3), padding="VALID", rngs=rngs),  # 8x8 -> 6x6
        nn.Flatten(),
        nnx.Linear(4 * 6 * 6, 10, rngs=rngs),
        nn.LIF((10,), beta=0.8, rngs=rngs),
    )
    x = jax.random.normal(jax.random.PRNGKey(12), (4, 3, 8, 8, 2))  # (T,B,H,W,C)
    _, graph = _roundtrip(original, (2, 8, 8), (10,), x)

    # Exported conv output is channels-first (C_out, N_x, N_y) = (4, 6, 6).
    assert tuple(int(d) for d in graph.nodes["layer_0"].output_type["output"]) == (
        4,
        6,
        6,
    )


@pytest.mark.parametrize(
    ("size", "conv_kwargs"),
    [
        (8, {"kernel_dilation": 2}),
        (8, {"feature_group_count": 2}),
        (9, {"strides": 2}),  # SAME pads (1, 1)
        (8, {"strides": 2, "padding": [(1, 0), (1, 0)]}),  # high pad never read
    ],
)
def test_nir_export_import_conv_attributes(size, conv_kwargs):
    """Dilation, feature groups and strided SAME padding must survive the round
    trip (they were exported as dilation=1, groups=1 and a stride-less 'same').
    """
    conv = nnx.Conv(2, 4, (3, 3), rngs=nnx.Rngs(0), **conv_kwargs)
    x = jax.random.normal(jax.random.PRNGKey(14), (4, 3, size, size, 2))
    out_shape = conv(x[0]).shape[1:]  # (H', W', C_out)
    original = nn.Sequential(conv, nn.IF(out_shape))
    _roundtrip(original, (2, size, size), (4, *out_shape[:2]), x)


@pytest.mark.parametrize("conv_kwargs", [{"strides": 2}, {"padding": [(0, 1), (0, 1)]}])
def test_to_nir_conv_asymmetric_padding_raises(conv_kwargs):
    """NIR pads both sides equally. On 8x8, SAME with stride 2 needs (0, 1),
    which a symmetric pad cannot reproduce, so the export must refuse it.
    """
    original = nn.Sequential(nnx.Conv(2, 4, (3, 3), rngs=nnx.Rngs(0), **conv_kwargs))
    with pytest.raises(NotImplementedError, match="padding"):
        spyx_nir.to_nir(original, {"input": (2, 8, 8)}, {"output": (4, 4, 4)})


def test_nir_export_import_sumpool_same_padding():
    """SAME-padding SumPool must export explicit (non-zero) NIR pad and re-import
    as a SAME pool, reproducing the original output on an odd spatial size.
    """
    rngs = nnx.Rngs(0)
    original = nn.Sequential(
        nnx.Conv(2, 4, (3, 3), rngs=rngs),  # SAME: 5x5 -> 5x5
        nn.IF((5, 5, 4)),
        nn.SumPool((2, 2), (2, 2), "SAME"),  # ceil(5/2) -> 3x3
        nn.Flatten(),
        nnx.Linear(4 * 3 * 3, 8, rngs=rngs),
        nn.LIF((8,), beta=0.8, rngs=rngs),
    )
    x = jax.random.normal(jax.random.PRNGKey(13), (4, 3, 5, 5, 2))  # (T,B,H,W,C)
    imported, graph = _roundtrip(original, (2, 5, 5), (8,), x)

    # SAME pool records a non-zero NIR pad amount ...
    assert bool((graph.nodes["layer_2"].padding != 0).any())
    # ... and re-imports as a SAME SumPool.
    pool = imported.layers[2]
    assert isinstance(pool, nn.SumPool)
    assert pool.padding == "SAME"


def test_nir_export_import_if():
    """IF export previously passed r=1 (int) to nir.IF, which requires arrays."""
    rngs = nnx.Rngs(0)
    original = nn.Sequential(nnx.Linear(10, 8, rngs=rngs), nn.IF((8,)))
    x = jax.random.normal(jax.random.PRNGKey(42), (7, 5, 10))
    _roundtrip(original, (10,), (8,), x)


def test_nir_export_import_flatten():
    """Flatten export previously built a malformed nir.Flatten (nested dict)."""
    rngs = nnx.Rngs(0)
    original = nn.Sequential(
        nn.Flatten(),
        nnx.Linear(2 * 3 * 3, 8, rngs=rngs),
        nn.LIF((8,), beta=0.8, rngs=rngs),
    )
    x = jax.random.normal(jax.random.PRNGKey(42), (7, 5, 2, 3, 3))
    _, graph = _roundtrip(original, (2, 3, 3), (8,), x)
    # NIR flatten node carries the flattened shape.
    assert int(graph.nodes["layer_0"].output_type["output"].prod()) == 2 * 3 * 3


def test_nir_export_import_conv_flatten_dense():
    """Conv -> Flatten -> Linear -> LIF (conv feature extractor + dense head)."""
    rngs = nnx.Rngs(0)
    original = nn.Sequential(
        nnx.Conv(2, 4, (3, 3), rngs=rngs),
        nn.Flatten(),
        nnx.Linear(4 * 8 * 8, 10, rngs=rngs),
        nn.LIF((10,), beta=0.8, rngs=rngs),
    )
    x = jax.random.normal(jax.random.PRNGKey(4), (5, 3, 8, 8, 2))  # (T, B, H, W, C)
    _roundtrip(original, (2, 8, 8), (10,), x)


def test_nir_export_import_spiking_conv():
    """Conv -> spatial LIF -> Flatten -> Linear -> LIF (SCNN with spiking conv).

    Exercises the channels-first (NIR) <-> channels-last (spyx) neuron-shape
    bridge for a neuron that follows a convolution.
    """
    rngs = nnx.Rngs(0)
    original = nn.Sequential(
        nnx.Conv(2, 4, (3, 3), rngs=rngs),
        nn.LIF((8, 8, 4), beta=0.8, rngs=rngs),  # spatial (H, W, C) state
        nn.Flatten(),
        nnx.Linear(4 * 8 * 8, 10, rngs=rngs),
        nn.LIF((10,), beta=0.9, rngs=rngs),
    )
    x = jax.random.normal(jax.random.PRNGKey(5), (5, 3, 8, 8, 2))
    _roundtrip(original, (2, 8, 8), (10,), x)


def test_nir_export_import_conv_sumpool_scnn():
    """Full SCNN: Conv -> spatial IF -> SumPool -> Conv -> Flatten -> Linear -> LIF.

    Covers channels-first (NIR) <-> channels-last (spyx) for SumPool as well as
    spiking convs.
    """
    rngs = nnx.Rngs(0)
    original = nn.Sequential(
        nnx.Conv(2, 4, (3, 3), rngs=rngs),
        nn.IF((8, 8, 4)),
        nn.SumPool((2, 2), (2, 2), "VALID"),  # (8,8,4) -> (4,4,4)
        nnx.Conv(4, 6, (3, 3), rngs=rngs),
        nn.Flatten(),
        nnx.Linear(6 * 4 * 4, 10, rngs=rngs),
        nn.LIF((10,), beta=0.8, rngs=rngs),
    )
    x = jax.random.normal(jax.random.PRNGKey(7), (4, 3, 8, 8, 2))  # (T,B,H,W,C)
    _roundtrip(original, (2, 8, 8), (10,), x)


def test_nir_export_import_psu_lif():
    """PSU_LIF is reset-free, so it exports to nir.LI (the reset-free leaky
    membrane) + nir.Threshold (the spike rule) -- a faithful, gap-free mapping
    that re-imports to a single PSU_LIF and reproduces the original output.
    """
    rngs = nnx.Rngs(0)
    original = nn.Sequential(
        nnx.Linear(10, 20, rngs=rngs),
        nn.PSU_LIF((20,), beta=0.8, threshold=1.0, rngs=rngs),
    )
    x = jax.random.normal(jax.random.PRNGKey(42), (7, 5, 10))  # (T, B, in)
    imported, graph = _roundtrip(original, (10,), (20,), x)

    # Structural check: PSU_LIF becomes an LI membrane + a Threshold, NOT an
    # nir.LIF (which would inject a reset PSU_LIF does not have).
    assert isinstance(graph.nodes["layer_1"], nir.LI)
    assert isinstance(graph.nodes["layer_1_threshold"], nir.Threshold)
    assert not any(isinstance(n, nir.LIF) for n in graph.nodes.values())

    # The re-imported layer is a single PSU_LIF with matching decay/threshold.
    assert isinstance(imported.layers[1], nn.PSU_LIF)
    assert jnp.allclose(original.layers[1].beta[...], imported.layers[1].beta[...])
    assert jnp.allclose(
        original.layers[1].threshold, imported.layers[1].threshold, atol=1e-6
    )


def test_nir_psu_lif_li_tau_matches_beta():
    """The exported nir.LI carries tau = dt / (1 - beta) for beta = 0.8, dt = 1."""
    rngs = nnx.Rngs(0)
    original = nn.Sequential(
        nnx.Linear(4, 6, rngs=rngs),
        nn.PSU_LIF((6,), beta=0.8, rngs=rngs),
    )
    graph = spyx_nir.to_nir(original, {"input": (4,)}, {"output": (6,)}, dt=1)
    li = graph.nodes["layer_1"]
    assert jnp.allclose(jnp.asarray(li.tau), 1.0 / (1.0 - 0.8), atol=1e-5)
    assert jnp.allclose(jnp.asarray(li.v_leak), 0.0)


def test_nir_export_resonatefire_not_implemented():
    """ResonateFire has no faithful NIR primitive (no complex / oscillatory
    node), so exporting it raises NotImplementedError rather than faking a
    real-valued mapping that would discard the oscillatory dynamics.
    """
    rngs = nnx.Rngs(0)
    model = nn.Sequential(
        nnx.Linear(8, 6, use_bias=False, rngs=rngs),
        phasor.ResonateFire((6,), lambda_init=0.1, omega_init=1.0, rngs=rngs),
    )
    with pytest.raises(NotImplementedError, match="ResonateFire"):
        spyx_nir.to_nir(model, {"input": (8,)}, {"output": (6,)})


@pytest.mark.parametrize("layer_cls", [nn.LI, nn.ALIF])
def test_to_nir_unsupported_layer_raises(layer_cls):
    """A layer without a NIR mapping must abort the export.

    Skipping it wires the previous node straight to the next one, so the
    returned graph describes a different network (here the Linear layer
    without the neuron that follows it).
    """
    rngs = nnx.Rngs(0)
    model = nn.Sequential(
        nnx.Linear(3, 4, rngs=rngs),
        layer_cls((4,), rngs=rngs),
    )
    with pytest.raises(NotImplementedError, match=rf"\({layer_cls.__name__}\)"):
        spyx_nir.to_nir(model, {"input": (3,)}, {"output": (4,)})


@pytest.mark.parametrize("dt", [1, 1e-4])
@pytest.mark.parametrize(
    "neuron",
    [nn.IF, nn.LIF, nn.CuBaLIF, nn.PSU_LIF, nn.RIF, nn.RLIF, nn.RCuBaLIF],
)
def test_exported_neuron_matches_forward_euler(neuron, dt):
    """The exported node itself must integrate its input as Spyx does.

    Round trips cannot see this: ``from_nir`` ignores ``r`` and ``w_in``. Here a
    forward-Euler step of the NIR equations is compared with Spyx's membrane,
    with the threshold out of reach so that no reset takes part. The current is
    updated before the membrane, as in Spyx; a simulator that updates both at
    once has the same current-based membrane one step later.
    """
    decays = {
        nn.LIF: {"beta": 0.9},
        nn.RLIF: {"beta": 0.9},
        nn.PSU_LIF: {"beta": 0.9},
        nn.CuBaLIF: {"alpha": 0.7, "beta": 0.9},
        nn.RCuBaLIF: {"alpha": 0.7, "beta": 0.9},
    }.get(neuron, {})
    layer = neuron((3,), threshold=1e6, rngs=nnx.Rngs(0), **decays)
    graph = spyx_nir.to_nir(nn.Sequential(layer), {"input": (3,)}, {"output": (3,)}, dt)
    node = graph.nodes["layer_0"]
    if isinstance(node, nir.NIRGraph):
        node = node.nodes["layer_0.lif"]

    xs = np.random.default_rng(0).normal(size=(30, 3))
    state = layer.initial_state(1)
    v, i = np.zeros(3), np.zeros(3)
    for x in xs:
        _, state = layer(jnp.asarray(x, jnp.float32)[None], state)
        if isinstance(node, nir.IF):
            v = v + dt * node.r * x
        elif isinstance(node, nir.CubaLIF):
            i = i + dt / node.tau_syn * (node.w_in * x - i)
            v = v + dt / node.tau_mem * (node.v_leak - v + node.r * i)
        else:
            v = v + dt / node.tau * (node.v_leak - v + node.r * x)
        membrane = np.asarray(jax.tree.leaves(state)[0]).reshape(-1)[:3]
        np.testing.assert_allclose(v, membrane, atol=1e-4)


def test_to_nir_omits_inference_identities():
    """Layers that do nothing at inference are left out, not refused."""
    rngs = nnx.Rngs(0)
    plain = [nnx.Linear(3, 4, rngs=rngs), nn.LIF((4,), beta=0.8, rngs=rngs)]
    helpers = [nnx.Dropout(0.5, rngs=rngs), nn.ActivityRegularization((4,))]
    shapes = ({"input": (3,)}, {"output": (4,)})
    graph = spyx_nir.to_nir(
        nn.Sequential(plain[0], helpers[0], plain[1], helpers[1]), *shapes
    )
    ref, _ = nn.run(nn.Sequential(*plain), x := jnp.ones((6, 2, 3)))
    _, out = spyx_nir.from_nir(graph, x, dt=1)
    assert len(graph.nodes) == 4
    assert jnp.allclose(ref, out, atol=1e-5)


def test_to_nir_quantized_raises():
    """NIR cannot carry quantization (fp32 weights + continuous time constants,
    no int8/scale fields), so exporting a qwix-quantized model must raise a
    clear ValueError telling the user to export *before* quantizing — not
    silently drop the quantization (QAT) or crash on the wrapped kernel (PTQ).
    """
    pytest.importorskip("qwix")
    from spyx import quant

    rngs = nnx.Rngs(0)
    model = nn.Sequential(
        nnx.Linear(16, 8, use_bias=False, rngs=rngs),
        nn.LIF((8,), beta=0.8, rngs=rngs),
        nnx.Linear(8, 4, use_bias=False, rngs=rngs),
        nn.LI((4,), rngs=rngs),
    )
    b = 4
    sample_x = jnp.zeros((b, 16))
    sample_state = model.initial_state(b)

    # PTQ swaps the kernel for a quantized-array wrapper; QAT keeps fp32 but
    # tags the layers. Both must be refused with the same clear guidance.
    for mode in ("ptq", "qat"):
        qmodel = quant.quantize(model, sample_x, sample_state, mode=mode)
        with pytest.raises(ValueError, match="quantiz"):
            spyx_nir.to_nir(qmodel, {"input": (16,)}, {"output": (4,)})


def test_from_nir_return_all_states():
    """return_all_states yields (outputs, per-layer states)."""
    rngs = nnx.Rngs(0)
    original = nn.Sequential(
        nnx.Linear(10, 20, rngs=rngs), nn.LIF((20,), beta=0.8, rngs=rngs)
    )
    graph = spyx_nir.to_nir(original, {"input": (10,)}, {"output": (20,)})
    x = jax.random.normal(jax.random.PRNGKey(6), (7, 5, 10))

    _, outputs = spyx_nir.from_nir(graph, x, dt=1)
    assert outputs.shape == (7, 5, 20)

    _, (outputs2, states) = spyx_nir.from_nir(graph, x, dt=1, return_all_states=True)
    assert jnp.allclose(outputs, outputs2)
    # states mirror initial_state (a per-layer list); the LIF membrane trace is
    # captured at every timestep -> leading time axis of length T.
    lif_state = states[1]
    assert lif_state.shape == (7, 5, 20)


if __name__ == "__main__":
    test_nir_export_import_lif()
    test_nir_export_import_cubalif()
    test_nir_export_import_rlif()
    test_nir_export_import_rcubalif()
    test_nir_export_import_if()
    test_nir_export_import_flatten()
    test_nir_export_import_conv_flatten_dense()
    test_nir_export_import_spiking_conv()
    test_nir_export_import_psu_lif()
    test_nir_psu_lif_li_tau_matches_beta()
    test_from_nir_return_all_states()
    print("NIR tests passed!")


@pytest.mark.parametrize("layer_cls", [nn.RIF, nn.RLIF, nn.RCuBaLIF])
def test_nir_recurrent_edges_describe_the_layer(layer_cls):
    """Running the exported subgraph along its edges reproduces the Spyx layer.

    Round trips cannot see a wrong edge, because ``from_nir`` reads the nodes of
    the subgraph and not its edges. Each node input is the sum of its
    predecessors; neurons take forward-Euler steps with Spyx's reset.
    """
    size, steps = 4, 50
    layer = layer_cls((size,), rngs=nnx.Rngs(0))
    layer.recurrent_w[...] = 0.5 * jax.random.normal(jax.random.PRNGKey(1), (size,) * 2)
    graph = spyx_nir.to_nir(
        layer, {"input": np.array([size])}, {"output": np.array([size])}
    ).nodes["layer_0"]
    lif, w_rec = graph.nodes["layer_0.lif"], graph.nodes["layer_0.w_rec"].weight

    x = np.asarray(jax.random.uniform(jax.random.PRNGKey(0), (steps, size)))
    v, current, out = np.zeros(size), np.zeros(size), []
    for x_t in x:
        spikes = (v > lif.v_threshold).astype(float)
        value = {"layer_0.input": x_t, "layer_0.lif": spikes}

        def total_input(node, value=value):
            return sum(value[a] for a, b in graph.edges if b == node)

        value["layer_0.w_rec"] = w_rec @ total_input("layer_0.w_rec")
        drive = total_input("layer_0.lif")
        if layer_cls is nn.RIF:
            v = v + lif.r * drive - spikes * lif.v_threshold
        elif layer_cls is nn.RLIF:
            v = v + (lif.r * drive - v) / lif.tau - spikes * lif.v_threshold
        else:
            v = v - spikes * lif.v_threshold
            current = current + (lif.w_in * drive - current) / lif.tau_syn
            v = v + (lif.r * current - v) / lif.tau_mem
        out.append(spikes)

    ref, _ = nn.run(nn.Sequential(layer), jnp.asarray(x)[:, None, :])
    assert ref.sum() > 0
    np.testing.assert_array_equal(np.asarray(ref)[:, 0], np.array(out))


def _flat_recurrent_graph(edges):
    ones = np.ones(3)
    return nir.NIRGraph(
        nodes={
            "input": nir.Input({"input": np.array([3])}),
            "rec.lif": nir.LIF(tau=2 * ones, r=ones, v_leak=0 * ones, v_threshold=ones),
            "rec.w": nir.Linear(np.eye(3)),
            "output": nir.Output({"output": np.array([3])}),
        },
        edges=edges,
    )


@pytest.mark.parametrize(
    "edges",
    [
        # The first order used to loop forever; the others dropped the recurrence.
        "input>rec.w rec.w>rec.lif rec.lif>rec.w rec.lif>output",
        "input>rec.w rec.w>rec.lif rec.lif>output rec.lif>rec.w",
        "input>rec.lif input>rec.w rec.w>rec.lif rec.lif>output rec.lif>rec.w",
    ],
)
def test_from_nir_rejects_graphs_it_cannot_represent(edges):
    graph = _flat_recurrent_graph([tuple(e.split(">")) for e in edges.split()])
    with pytest.raises(ValueError, match="cycle|not part of it"):
        spyx_nir.from_nir(graph, jnp.ones((2, 1, 3)))


def test_from_nir_groups_a_flat_recurrent_layer():
    edges = "input>rec.lif rec.lif>rec.w rec.w>rec.lif rec.lif>output"
    graph = _flat_recurrent_graph([tuple(e.split(">")) for e in edges.split()])
    model, _ = spyx_nir.from_nir(graph, jnp.ones((2, 1, 3)))
    assert [type(layer) for layer in model.layers] == [nn.RLIF]
    assert ("rec.input", "rec.lif") in graph.nodes["rec"].edges


def _chain(*nodes, size=3):
    names = [f"n{i}" for i in range(len(nodes))]
    path = ["input", *names, "output"]
    return nir.NIRGraph(
        nodes={
            "input": nir.Input({"input": np.array([size])}),
            **dict(zip(names, nodes, strict=True)),
            "output": nir.Output({"output": np.array([size])}),
        },
        edges=list(zip(path[:-1], path[1:], strict=True)),
    )


_ONES = np.ones(3, dtype=np.float32)


@pytest.mark.parametrize(
    "node",
    [
        nir.Scale(10 * _ONES),
        nir.Threshold(_ONES),
        nir.I(r=_ONES),
        nir.Delay(_ONES),
        nir.CubaLI(tau_mem=2 * _ONES, tau_syn=2 * _ONES, r=_ONES, v_leak=0 * _ONES),
    ],
    ids=lambda node: type(node).__name__,
)
def test_from_nir_unsupported_node_raises(node):
    """These nodes were skipped, so the imported model returned its input."""
    with pytest.raises(NotImplementedError, match=rf"'n0' \({type(node).__name__}\)"):
        spyx_nir.from_nir(_chain(node), jnp.ones((2, 1, 3)))


@pytest.mark.parametrize("field", ["v_leak", "v_reset"])
def test_from_nir_nonzero_rest_or_reset_raises(field):
    params = {"tau": 2 * _ONES, "r": _ONES, "v_leak": 0 * _ONES, "v_threshold": _ONES}
    params[field] = 0.5 * _ONES
    with pytest.raises(NotImplementedError, match=field):
        spyx_nir.from_nir(_chain(nir.LIF(**params)), jnp.ones((2, 1, 3)))


def test_from_nir_partial_flatten_raises():
    graph = nir.NIRGraph(
        nodes={
            "input": nir.Input({"input": np.array([2, 3, 4])}),
            "flatten": nir.Flatten(np.array([2, 3, 4]), start_dim=1, end_dim=-1),
            "output": nir.Output({"output": np.array([2, 12])}),
        },
        edges=[("input", "flatten"), ("flatten", "output")],
    )
    with pytest.raises(NotImplementedError, match="start_dim"):
        spyx_nir.from_nir(graph, jnp.ones((2, 1, 3, 4, 2)))


def test_from_nir_groups_a_flat_recurrent_if():
    graph = _flat_recurrent_graph(
        [
            ("input", "rec.lif"),
            ("rec.lif", "rec.w"),
            ("rec.w", "rec.lif"),
            ("rec.lif", "output"),
        ]
    )
    graph.nodes["rec.lif"] = nir.IF(r=np.ones(3), v_threshold=np.ones(3))
    model, _ = spyx_nir.from_nir(graph, jnp.ones((2, 1, 3)))
    assert [type(layer) for layer in model.layers] == [nn.RIF]


def _recurrent_bias_graph(first):
    ones = np.ones(3)
    neuron = nir.LIF(tau=2 * ones, r=2 * ones, v_leak=0 * ones, v_threshold=ones)
    recurrent = nir.NIRGraph(
        nodes={
            "input": nir.Input({"input": np.array([3])}),
            "lif": neuron,
            "w": nir.Affine(0.2 * np.eye(3), np.array([0.6, 0.0, 0.3])),
            "output": nir.Output({"output": np.array([3])}),
        },
        edges=[("input", "lif"), ("lif", "w"), ("w", "lif"), ("lif", "output")],
    )
    return _chain(first, recurrent)


def test_from_nir_keeps_recurrent_bias():
    """The recurrent bias is a constant input, added to the dense layer before."""
    bias = np.array([0.1, 0.2, 0.3])
    graph = _recurrent_bias_graph(nir.Affine(np.eye(3), bias))
    x = jax.random.uniform(jax.random.PRNGKey(0), (20, 1, 3))
    _, out = spyx_nir.from_nir(graph, x)

    v, spikes = np.zeros(3), []
    for x_t in np.asarray(x[:, 0]):
        s = (v > 1).astype(float)
        spikes.append(s)
        v = 0.5 * v - s + x_t + bias + 0.2 * s + np.array([0.6, 0.0, 0.3])
    assert np.sum(spikes) > 0
    np.testing.assert_array_equal(out[:, 0], spikes)
    np.testing.assert_array_equal(graph.nodes["n0"].bias, bias)  # unchanged


def test_from_nir_recurrent_bias_without_dense_bias_raises():
    graph = _recurrent_bias_graph(nir.Linear(np.eye(3)))
    with pytest.raises(NotImplementedError, match="bias"):
        spyx_nir.from_nir(graph, jnp.ones((2, 1, 3)))
