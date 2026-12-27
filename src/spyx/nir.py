import dataclasses

import jax
import jax.numpy as jnp
import nir
import numpy as np
from flax import nnx

from .nn import (
    IF,
    LIF,
    PSU_LIF,
    RIF,
    RLIF,
    ActivityRegularization,
    CuBaLIF,
    Flatten,
    RCuBaLIF,
    Sequential,
    SumPool,
    run,
)
from .phasor import ResonateFire


def reorder_layers(init_params, trained_params):
    """
    Some optimization libraries may permute the keys of the network's PyTree;
    this is an issue as exporting to NIR assumes the keys are in their original order
    after initializing the network. This simple function takes the original and trained parameters
    and returns the trained parameters in the proper order for exportation.
    """
    return {k: trained_params[k] for k in init_params.keys()}


def _create_rnn_subgraph(graph: nir.NIRGraph, lif_nk: str, w_nk: str) -> nir.NIRGraph:
    """Take a NIRGraph plus the node keys for a LIF and a W_rec, and return a new NIRGraph
    which has the RNN subgraph replaced with a subgraph (i.e., a single NIRGraph node).
    """
    sg_key = lif_nk.split(".")[0]

    sg_edges = [
        (lif_nk, w_nk),
        (w_nk, lif_nk),
        (lif_nk, f"{sg_key}.output"),
        (f"{sg_key}.input", lif_nk),
    ]
    sg_nodes = {
        lif_nk: graph.nodes[lif_nk],
        w_nk: graph.nodes[w_nk],
        f"{sg_key}.input": nir.Input(graph.nodes[lif_nk].input_type),  # ty: ignore[unresolved-attribute]  # untyped NIR node
        f"{sg_key}.output": nir.Output(graph.nodes[lif_nk].output_type),  # ty: ignore[unresolved-attribute]  # untyped NIR node
    }
    sg = nir.NIRGraph(nodes=sg_nodes, edges=sg_edges)

    graph.edges = [e for e in graph.edges if e not in [(lif_nk, w_nk), (w_nk, lif_nk)]]
    graph.nodes = {k: v for k, v in graph.nodes.items() if k not in [lif_nk, w_nk]}

    graph.edges = [(e[0], sg_key) if e[1] == lif_nk else e for e in graph.edges]
    graph.edges = [(sg_key, e[1]) if e[0] == lif_nk else e for e in graph.edges]

    graph.nodes[sg_key] = sg
    return graph


def _replace_rnn_subgraph_with_nirgraph(graph: nir.NIRGraph) -> nir.NIRGraph:
    """Take a NIRGraph and replace any RNN subgraphs with a single NIRGraph node."""
    if len(set(graph.edges)) != len(graph.edges):
        print("[WARNING] duplicate edges found, removing")
        graph.edges = list(set(graph.edges))

    for edge1 in graph.edges:
        for edge2 in graph.edges:
            if not edge1 == edge2:
                if edge1[0] == edge2[1] and edge1[1] == edge2[0]:
                    lif_nk = edge1[0]
                    lif_n = graph.nodes[lif_nk]
                    w_nk = edge1[1]
                    w_n = graph.nodes[w_nk]
                    is_lif = isinstance(lif_n, (nir.IF, nir.LIF, nir.CubaLIF))
                    is_dense = isinstance(w_n, (nir.Affine, nir.Linear))
                    w_out_nk = [e[1] for e in graph.edges if e[0] == w_nk]
                    w_in_nk = [e[0] for e in graph.edges if e[1] == w_nk]
                    is_rnn = len(w_out_nk) == 1 and len(w_in_nk) == 1
                    if is_rnn and is_lif and is_dense:
                        print("[INFO] found RNN subgraph, replacing with NIRGraph node")
                        graph = _create_rnn_subgraph(graph, edge1[0], edge1[1])
    return graph


def _parse_rnn_subgraph(graph: nir.NIRGraph) -> tuple:
    sub_nodes = graph.nodes.values()
    assert len(sub_nodes) == 4, "only 4-node RNN allowed in subgraph"
    try:
        input_node = [n for n in sub_nodes if isinstance(n, nir.Input)][0]
        output_node = [n for n in sub_nodes if isinstance(n, nir.Output)][0]
        # RIF exports its recurrent neuron as nir.IF (no leak), so IF must be in
        # this lookup or the RIF subgraph import raises "could not find all nodes".
        lif_node = [
            n for n in sub_nodes if isinstance(n, (nir.IF, nir.LIF, nir.CubaLIF))
        ][0]
        wrec_node = [n for n in sub_nodes if isinstance(n, (nir.Affine, nir.Linear))][0]
    except IndexError:
        raise ValueError(
            "invalid RNN subgraph - could not find all required nodes"
        ) from None
    lif_size = list(input_node.input_type.values())[0][0]
    assert lif_size == list(output_node.output_type.values())[0][0], (
        "output size mismatch"
    )
    assert lif_size == lif_node.v_threshold.size, "lif size mismatch (v_threshold)"
    assert lif_size == wrec_node.weight.shape[0], "w_rec shape mismatch"
    assert lif_size == wrec_node.weight.shape[1], "w_rec shape mismatch"

    return lif_node, wrec_node, lif_size


# --- shape conventions -------------------------------------------------------
# NIR tensors are channels-first (C, H, W); spyx / NNX run channels-last
# (B, H, W, C). A spyx neuron after a conv therefore holds channels-last
# (H, W, C) state/parameters. These helpers bridge the two so that
# convolutional models round-trip.


def _spyx_param_to_nir(param, nir_shape):
    """spyx neuron param -> NIR array of ``nir_shape`` (channels-first).

    A scalar fills the shape; a channels-last (H, W, C) param is transposed to
    channels-first (C, H, W); a 1-D (dense) param is returned unchanged.
    """
    p = np.asarray(param, dtype=np.float32)
    nir_shape = tuple(int(d) for d in nir_shape)
    if p.ndim == 0:
        return np.full(nir_shape, float(p), dtype=np.float32)
    if len(nir_shape) == 3:  # (H, W, C) -> (C, H, W)
        return p.transpose(2, 0, 1).astype(np.float32)
    return p.astype(np.float32)


def _nir_to_spyx_shape(shape):
    """NIR channels-first (C, H, W) -> spyx channels-last (H, W, C); 1-D unchanged."""
    shape = tuple(int(d) for d in shape)
    return (shape[1], shape[2], shape[0]) if len(shape) == 3 else shape


def _nir_to_spyx_param(arr):
    """Transpose a channels-first (C, H, W) NIR param to channels-last (H, W, C)."""
    a = np.asarray(arr)
    return a.transpose(1, 2, 0) if a.ndim == 3 else a


def _input_gain(tau, dt):
    """NIR ``r`` (or ``w_in``) that makes one ``dt`` step add the input unscaled.

    Spyx neurons compute ``V = beta * V + x``. A forward-Euler step of NIR's
    ``tau * dv/dt = (v_leak - v) + r * I`` with ``beta = 1 - dt / tau`` adds
    ``(dt / tau) * r * I``, which is ``I`` when ``r = tau / dt``.
    """
    return tau / dt


def _pair(value):
    """Expand an nnx int-or-sequence conv option (None meaning 1) to 2 ints."""
    values = np.atleast_1d(np.asarray(1 if value is None else value)).astype(int)
    return tuple(int(v) for v in (values.tolist() * 2 if values.size == 1 else values))


def _nnx_pad_to_nir(layer, spatial):
    """Translate an ``nnx.Conv`` padding to NIR's convolution padding form.

    NIR accepts the lowercase strings ``'same'`` / ``'valid'`` or explicit
    integer pad amounts per spatial dim, applied to both sides. nnx stores an
    uppercase ``'SAME'`` / ``'VALID'`` string or ``(low, high)`` pairs. NIR's
    ``'same'`` keeps the input size, which matches nnx ``'SAME'`` only for
    stride 1, so a strided ``'SAME'`` is written as explicit pad amounts.

    Explicit pads are written as the low pad of each dim. A conv reads the
    same windows with ``(low, low)`` as with ``(low, high)`` when the output
    size is unchanged (the extra high pad is never read); otherwise NIR cannot
    represent the padding and the export is refused.

    :param layer: the ``nnx.Conv`` being exported.
    :param spatial: its input spatial size ``(N_x, N_y)``.
    :raises NotImplementedError: if the padding is not symmetric enough for NIR.
    """
    pad = layer.padding
    strides = _pair(layer.strides)
    if isinstance(pad, str):
        if pad.upper() != "SAME" or strides == (1, 1):
            return pad.lower()
    span = [
        d * (k - 1) + 1
        for d, k in zip(
            _pair(layer.kernel_dilation), _pair(layer.kernel_size), strict=True
        )
    ]
    if isinstance(pad, str):
        # nnx SAME: output ceil(n / s), extra pad on the high side.
        totals = [
            max(0, (-(-n // s) - 1) * s + w - n)
            for n, s, w in zip(spatial, strides, span, strict=True)
        ]
        pad = [(t // 2, t - t // 2) for t in totals]
    pairs = [(int(lo), int(hi)) for lo, hi in pad]
    for n, (lo, hi), s, w in zip(spatial, pairs, strides, span, strict=True):
        if (n + lo + hi - w) // s != (n + 2 * lo - w) // s:
            raise NotImplementedError(
                f"{type(layer).__name__} padding {layer.padding!r} needs (low, "
                f"high) = ({lo}, {hi}) for input size {n} and stride {s}; NIR "
                "pads both sides equally and cannot represent it. Use explicit "
                "symmetric padding or an input size that needs none."
            )
    return tuple(lo for lo, _hi in pairs)


def _nir_node_to_spyx_module(node, rngs: nnx.Rngs):
    """Converts a single NIR node to a Spyx/NNX module."""

    if isinstance(node, (nir.Input, nir.Output)):
        return None

    elif isinstance(node, nir.Affine):
        return nnx.Linear(node.weight.shape[1], node.weight.shape[0], rngs=rngs)

    elif isinstance(node, nir.Linear):
        return nnx.Linear(
            node.weight.shape[1], node.weight.shape[0], use_bias=False, rngs=rngs
        )

    elif isinstance(node, nir.Conv2d):
        # nir stores 'same'/'valid' as a lowercase string, or an int pair.
        pad = node.padding
        if isinstance(pad, str):
            padding = pad.upper()  # nnx.Conv wants 'SAME' / 'VALID'
        else:
            p0, p1 = int(pad[0]), int(pad[1])
            padding = [(p0, p0), (p1, p1)]
        stride = np.atleast_1d(np.asarray(node.stride)).tolist()
        strides = tuple(int(s) for s in (stride * 2 if len(stride) == 1 else stride))
        return nnx.Conv(
            in_features=int(node.weight.shape[1]),  # OIHW
            out_features=int(node.weight.shape[0]),
            kernel_size=tuple(int(k) for k in node.weight.shape[-2:]),
            strides=strides,
            padding=padding,
            kernel_dilation=_pair(node.dilation),
            use_bias=node.bias is not None,
            rngs=rngs,
        )

    elif isinstance(node, nir.SumPool2d):
        ksize = tuple(int(k) for k in np.atleast_1d(node.kernel_size))
        stride = tuple(int(s) for s in np.atleast_1d(node.stride))
        # spyx SumPool only models VALID / SAME; a non-zero NIR pad amount means
        # SAME (export records zeros for VALID, non-zero for SAME).
        pad = np.atleast_1d(np.asarray(node.padding))
        padding = "SAME" if np.any(pad != 0) else "VALID"
        # spyx runs channels-last, so pool the trailing spatial axes.
        return SumPool(ksize, stride, padding, channel_axis=-1)

    elif isinstance(node, nir.IF):
        return IF(
            _nir_to_spyx_shape(node.r.shape),
            threshold=_nir_to_spyx_param(node.v_threshold),
        )

    elif isinstance(node, nir.LIF):
        return LIF(
            _nir_to_spyx_shape(node.tau.shape),
            threshold=_nir_to_spyx_param(node.v_threshold),
            rngs=rngs,
        )

    elif isinstance(node, nir.CubaLIF):
        return CuBaLIF(
            _nir_to_spyx_shape(node.tau_syn.shape),
            threshold=_nir_to_spyx_param(node.v_threshold),
            rngs=rngs,
        )

    elif isinstance(node, nir.Flatten):
        if np.size(node.output_type["output"]) != 1:
            raise NotImplementedError(
                f"nir.Flatten with start_dim={node.start_dim} and "
                f"end_dim={node.end_dim} keeps some dimensions; Spyx's Flatten "
                "keeps none."
            )
        return Flatten()

    elif isinstance(node, nir.NIRGraph):
        lif_node, wrec_node, lif_size = _parse_rnn_subgraph(node)
        if isinstance(lif_node, nir.IF):
            # RIF inherits its spike threshold from v_threshold, matching the
            # non-recurrent IF path above (nir.IF has no v_leak attribute).
            return RIF((lif_size,), threshold=lif_node.v_threshold, rngs=rngs)
        elif isinstance(lif_node, nir.LIF):
            return RLIF((lif_size,), threshold=lif_node.v_threshold, rngs=rngs)
        else:
            return RCuBaLIF((lif_size,), threshold=lif_node.v_threshold, rngs=rngs)

    return None


def _check_rest_and_reset(key, node):
    """Refuse a neuron that does not rest at, and reset from, 0 as Spyx's do."""
    for name in ("v_leak", "v_reset"):
        value = getattr(node, name, None)
        if value is not None and np.any(np.asarray(value) != 0):
            raise NotImplementedError(
                f"NIR node {key!r} ({type(node).__name__}) has a non-zero {name}, "
                "which Spyx neurons do not have."
            )


def _move_recurrent_bias(nir_graph: nir.NIRGraph, path: list[str]) -> nir.NIRGraph:
    """Move the bias of each recurrent weight to the dense layer before it.

    Spyx's recurrent layers have no bias. The bias is added to the neuron's input
    at every step, so adding it to the bias of the ``Affine`` that feeds the
    neuron gives the same network. ``path`` lists the node keys in order.

    :raises NotImplementedError: if no ``Affine`` comes just before the neuron.
    """
    nodes = dict(nir_graph.nodes)
    for prev, key in zip(path[:-1], path[1:], strict=True):
        node = nodes[key]
        if not isinstance(node, nir.NIRGraph):
            continue
        _, wrec_node, _ = _parse_rnn_subgraph(node)
        bias = getattr(wrec_node, "bias", None)
        if bias is None or not np.any(bias):
            continue
        dense = nodes[prev]
        if not isinstance(dense, nir.Affine):
            raise NotImplementedError(
                f"NIR node {key!r} has a recurrent bias. Spyx's recurrent layers "
                "have none, and it can only be moved to a nir.Affine just before."
            )
        nodes[prev] = dataclasses.replace(dense, bias=dense.bias + bias)
    return nir.NIRGraph(nodes=nodes, edges=nir_graph.edges)


def _build_model(nir_graph: nir.NIRGraph, dt: float, rngs: nnx.Rngs) -> Sequential:
    """Reconstruct the Spyx/NNX Sequential from a NIR graph (no execution)."""

    nir_graph = _replace_rnn_subgraph_with_nirgraph(nir_graph)

    # Simple linear ordering for now as per original.
    # In a real graph, we'd need a more complex assembly.

    modules = []
    node_keys = []

    # We'll use a simple sequential model based on the node order in nir_graph.edges
    # This is a simplification. Original used ordered_edge_list.
    # I'll keep the ordered_edge_list logic.

    def _find_tuple_with_first_element(lst, value):
        return next((tup for tup in lst if tup[0] == value), None)

    def _order_edge_list(edge_list):
        curr_node, next_node = "input", None
        ordered_list = []
        visited = {curr_node}
        while next_node != "output":
            tup = _find_tuple_with_first_element(edge_list, curr_node)
            if tup is None:
                break
            ordered_list.append(tup)
            next_node = tup[1]
            if next_node in visited:
                raise ValueError(
                    f"NIR graph has a cycle through node {next_node!r} that is not "
                    "a recurrent layer Spyx can import. Spyx expects "
                    "input -> neuron, neuron <-> w_rec, neuron -> output."
                )
            visited.add(next_node)
            curr_node = next_node
        # Following one edge per node is only right for a chain. Leaving edges out
        # would silently import a different network.
        skipped = [edge for edge in edge_list if edge not in ordered_list]
        if skipped:
            raise ValueError(
                "Spyx imports NIR graphs that are a single chain from 'input' to "
                f"'output'; these edges are not part of it: {skipped}"
            )
        return ordered_list

    sorted_edges = _order_edge_list(nir_graph.edges)
    nir_graph = _move_recurrent_bias(nir_graph, [src for src, _ in sorted_edges])

    # Node keys already consumed by a preceding node (e.g. the nir.Threshold that
    # follows a nir.LI is folded into a single PSU_LIF, so it is not rebuilt as a
    # standalone module).
    consumed: set[str] = set()

    for _i, (src, _dst) in enumerate(sorted_edges):
        if src == "input":
            continue
        if src in consumed:
            continue
        node = nir_graph.nodes[src]

        _check_rest_and_reset(src, node)
        if isinstance(node, nir.NIRGraph):
            _check_rest_and_reset(src, _parse_rnn_subgraph(node)[0])

        # PSU_LIF exports to a reset-free leaky integrator (nir.LI) immediately
        # followed by a nir.Threshold. Recombine that pair back into a single
        # PSU_LIF here so the Spyx -> NIR -> Spyx roundtrip is symmetric.
        if isinstance(node, nir.LI):
            thr_node = nir_graph.nodes.get(_dst)
            if not isinstance(thr_node, nir.Threshold):
                raise ValueError(
                    "nir.LI without a following nir.Threshold has no Spyx module "
                    "(Spyx only emits LI as the membrane half of a PSU_LIF)."
                )
            consumed.add(_dst)
            threshold = _nir_to_spyx_param(thr_node.threshold)
            mod = PSU_LIF(
                _nir_to_spyx_shape(node.tau.shape),
                beta=None,
                threshold=threshold,
                rngs=rngs,
            )
            mod.beta[...] = jnp.array(_nir_to_spyx_param(1 - (dt / node.tau)))
            modules.append(mod)
            node_keys.append(src)
            continue

        mod = _nir_node_to_spyx_module(node, rngs)
        if mod is None:
            # Skipping the node would import a different network.
            raise NotImplementedError(
                f"NIR node {src!r} ({type(node).__name__}) has no Spyx equivalent, "
                "so the imported model would not describe this graph."
            )
        else:
            modules.append(mod)
            node_keys.append(src)

            # Parameter loading
            if isinstance(node, nir.Affine):
                mod.kernel[...] = jnp.array(node.weight.T)
                mod.bias[...] = jnp.array(node.bias)
            elif isinstance(node, nir.Linear):
                mod.kernel[...] = jnp.array(node.weight.T)
            elif isinstance(node, nir.Conv2d):
                # NIR weight is OIHW; NNX Conv kernel is HWIO.
                weight = node.weight.transpose((2, 3, 1, 0))
                mod.kernel[...] = jnp.array(weight)
                if node.bias is not None:
                    mod.bias[...] = jnp.array(node.bias)
            elif isinstance(node, nir.LIF):
                mod.beta[...] = jnp.array(_nir_to_spyx_param(1 - (dt / node.tau)))
            elif isinstance(node, nir.CubaLIF):
                mod.alpha[...] = jnp.array(_nir_to_spyx_param(1 - (dt / node.tau_syn)))
                mod.beta[...] = jnp.array(_nir_to_spyx_param(1 - (dt / node.tau_mem)))
            elif isinstance(node, nir.NIRGraph):
                lif_node, wrec_node, _ = _parse_rnn_subgraph(node)
                # NIR weight is (out, in); spyx recurrent_w is (hidden, hidden).
                # For recurrent layers in_features == out_features, but transpose
                # anyway to honour the (in, out) convention shared with nnx.Linear.
                mod.recurrent_w[...] = jnp.array(wrec_node.weight.T)
                if isinstance(lif_node, nir.LIF):
                    mod.beta[...] = jnp.array(1 - (dt / lif_node.tau))
                elif isinstance(lif_node, nir.CubaLIF):
                    mod.alpha[...] = jnp.array(1 - (dt / lif_node.tau_syn))
                    mod.beta[...] = jnp.array(1 - (dt / lif_node.tau_mem))
                # nir.IF carries no tau parameter; nothing to load for RIF.

    return Sequential(*modules)


def from_nir(
    nir_graph: nir.NIRGraph,
    input_data,
    dt: float = 1,
    *,
    return_all_states: bool = False,
    rngs: nnx.Rngs | None = None,
):
    """Reconstruct a Spyx/NNX model from a NIR graph and run it on ``input_data``.

    :param nir_graph: the NIR graph to import.
    :param input_data: time-major input, shape ``(T, B, ...)``; scanned over the
        leading time axis.
    :param dt: simulation timestep used to convert NIR time constants back to
        Spyx decay factors (must match the ``dt`` used on export).
    :raises ValueError: if the graph is not a single chain from ``input`` to
        ``output`` once its recurrent layers are grouped.
    :raises NotImplementedError: if a node has no Spyx equivalent (for example
        ``nir.Scale`` or ``nir.Delay``), a ``nir.Flatten`` keeps some dimensions,
        a neuron has a non-zero ``v_leak`` or ``v_reset``, or a recurrent weight
        has a bias and no ``nir.Affine`` comes just before the neuron to take it.
    :param return_all_states: when True, also return the per-layer neuron states
        at *every* timestep (e.g. membrane-potential traces), as a pytree of
        ``(T, B, ...)`` arrays mirroring ``model.initial_state``.
    :param rngs: optional ``nnx.Rngs`` for reconstructing the modules.
    :return: ``(model, outputs)`` where ``outputs`` is ``(T, B, ...)``; or
        ``(model, (outputs, states))`` when ``return_all_states`` is True.
    """
    if rngs is None:
        rngs = nnx.Rngs(0)

    model = _build_model(nir_graph, dt, rngs)

    if not return_all_states:
        outputs, _ = run(model, input_data)
        return model, outputs

    # Capture the per-layer state at each timestep (membrane traces, etc.).
    init_state = model.initial_state(input_data.shape[1])

    def _step(state, x_t):
        out, new_state = model(x_t, state)
        return new_state, (out, new_state)

    _, (outputs, states) = jax.lax.scan(_step, init_state, input_data)
    return model, (outputs, states)


def _spyx_recurrent_to_nirgraph(layer, node_key, dt) -> nir.NIRGraph:
    """Build the inner NIRGraph subgraph for an RIF / RLIF / RCuBaLIF layer.

    The subgraph mirrors the (input -> lif, lif <-> wrec, lif -> output)
    topology produced by ``_replace_rnn_subgraph_with_nirgraph`` so that a
    Spyx -> NIR -> Spyx roundtrip is symmetric.
    """
    hidden_shape = layer.hidden_shape
    threshold = np.full(hidden_shape, layer.threshold)
    v_leak = np.zeros(hidden_shape)

    if isinstance(layer, RIF):
        lif = nir.IF(r=np.full(hidden_shape, 1 / dt), v_threshold=threshold)
    elif isinstance(layer, RLIF):
        beta = np.array(layer.beta[...])
        if beta.ndim == 0:
            beta = np.full(hidden_shape, beta)
        tau = dt / (1 - beta)
        lif = nir.LIF(
            tau=tau,
            v_threshold=threshold,
            v_leak=v_leak,
            r=_input_gain(tau, dt),
        )
    else:  # RCuBaLIF
        alpha = np.array(layer.alpha[...])
        beta = np.array(layer.beta[...])
        if alpha.ndim == 0:
            alpha = np.full(hidden_shape, alpha)
        if beta.ndim == 0:
            beta = np.full(hidden_shape, beta)
        tau_mem, tau_syn = dt / (1 - beta), dt / (1 - alpha)
        lif = nir.CubaLIF(
            tau_mem=tau_mem,
            tau_syn=tau_syn,
            v_threshold=threshold,
            v_leak=v_leak,
            r=_input_gain(tau_mem, dt),
            w_in=_input_gain(tau_syn, dt),
        )

    # NIR Linear weight is (out, in); spyx recurrent_w is (in, out).
    wrec = nir.Linear(weight=np.array(layer.recurrent_w[...]).T)

    lif_nk = f"{node_key}.lif"
    w_nk = f"{node_key}.w_rec"
    sub_nodes = {
        lif_nk: lif,
        w_nk: wrec,
        f"{node_key}.input": nir.Input(input_type={"input": np.array(hidden_shape)}),
        f"{node_key}.output": nir.Output(
            output_type={"output": np.array(hidden_shape)}
        ),
    }
    sub_edges = [
        (f"{node_key}.input", lif_nk),
        (w_nk, lif_nk),
        (lif_nk, w_nk),
        (lif_nk, f"{node_key}.output"),
    ]
    return nir.NIRGraph(nodes=sub_nodes, edges=sub_edges)


def _is_quantized_layer(layer) -> bool:
    """True if ``layer`` carries qwix quantization state.

    qwix tags every quantized submodule with a ``qwix_path`` attribute and, in
    PTQ mode, swaps the plain fp32 kernel ``Variable`` for a quantized-array
    wrapper whose ``[...]`` value is no longer a bare ``jax.Array``. Either
    signal means the layer's weights no longer live on the plain fp32 grid that
    a NIR graph assumes, so :func:`to_nir` refuses rather than silently drop the
    quantization (see the ``ValueError`` it raises).
    """
    if hasattr(layer, "qwix_path"):
        return True
    kernel = getattr(layer, "kernel", None)
    if kernel is not None:
        try:
            value = kernel[...]
        except Exception:  # a quantized kernel wrapper may not support [...]
            return True
        if not isinstance(value, (jax.Array, np.ndarray)):
            return True
    return False


def to_nir(model, input_shape, output_shape, dt=1) -> nir.NIRGraph:
    """Converts a Spyx/NNX model to a NIR graph.

    :raises ValueError: if any layer is qwix-quantized. NIR stores fp32 weights
        and continuous time constants with no int8/int4 or scale/zero-point
        fields, so it cannot carry quantization; export to NIR *before*
        quantizing (or target ONNX + onnxruntime for an int8 deployment — see
        ``docs/how-to/deploy.md``).
    :raises NotImplementedError: if a layer has no NIR mapping (for example
        ``LI``, ``ALIF`` or ``ResonateFire``), so the export never returns a
        graph that leaves out part of the model (``ActivityRegularization``
        and ``nnx.Dropout`` are omitted: they do nothing at inference); or if a conv's padding needs
        more padding on one side than NIR's symmetric pads can express (for
        example a 3x3 ``SAME`` conv with stride 2 on an even input size)."""

    nodes = {"input": nir.Input(input_shape), "output": nir.Output(output_shape)}
    edges = []

    prev_node = "input"

    # We assume a sequential model for now
    if not isinstance(model, nnx.Sequential):
        layers = [model]
    else:
        layers = model.layers

    # Track the per-sample tensor shape (NIR shapes exclude the batch axis) so
    # nodes that need it — Conv2d (spatial dims) and Flatten (full shape) — can
    # be constructed correctly. NIR uses channels-first (C, N_x, N_y).
    _in = next(iter(input_shape.values()))
    cur_shape = tuple(int(d) for d in np.ravel(np.asarray(_in)))

    for i, layer in enumerate(layers):
        node_key = f"layer_{i}"

        if _is_quantized_layer(layer):
            raise ValueError(
                f"Layer {i} ({type(layer).__name__}) is qwix-quantized, but NIR "
                "export cannot carry quantization: a NIR graph stores fp32 "
                "weights and continuous time constants, with no int8/int4 or "
                "scale/zero-point fields to encode a quantized tensor. Export "
                "the model to NIR *before* quantizing it (or dequantize first). "
                "For an int8 deployment target, export to ONNX instead "
                "(spyx.experimental.onnx.to_onnx) and run it under onnxruntime. "
                "See docs/how-to/deploy.md."
            )

        if isinstance(layer, nnx.Linear):
            if layer.bias is not None:
                nodes[node_key] = nir.Affine(
                    np.array(layer.kernel[...].T), np.array(layer.bias[...])
                )
            else:
                nodes[node_key] = nir.Linear(np.array(layer.kernel[...].T))
            cur_shape = cur_shape[:-1] + (int(layer.kernel.shape[-1]),)

        elif isinstance(layer, nnx.Conv):
            kernel = np.array(layer.kernel[...])
            groups = int(layer.feature_group_count)
            if groups > 1:
                # nir 1.0.7 infers a conv's input channels from weight.shape[1]
                # and ignores `groups`, so a grouped weight fails type inference.
                # Export the equivalent dense kernel: each output-channel group
                # reads only its own input-channel block, zero elsewhere.
                kh, kw, cin_g, cout = kernel.shape
                cout_g = cout // groups
                dense = np.zeros((kh, kw, cin_g * groups, cout), kernel.dtype)
                for g in range(groups):
                    dense[
                        :, :, g * cin_g : (g + 1) * cin_g, g * cout_g : (g + 1) * cout_g
                    ] = kernel[:, :, :, g * cout_g : (g + 1) * cout_g]
                kernel = dense
            # NNX Conv is HWIO, NIR is OIHW
            weight = kernel.transpose((3, 2, 0, 1))
            spatial = tuple(cur_shape[-2:])  # (N_x, N_y)
            conv_node = nir.Conv2d(
                input_shape=spatial,  # required to disambiguate the shape
                weight=weight,
                bias=np.array(layer.bias[...]) if layer.bias is not None else None,
                dilation=_pair(layer.kernel_dilation),
                stride=layer.strides,
                # Honour the layer's actual padding (SAME / VALID / explicit)
                # instead of assuming SAME, which mis-shapes VALID convs.
                padding=_nnx_pad_to_nir(layer, spatial),
                groups=1,  # grouped kernels are exported dense, see above
            )
            nodes[node_key] = conv_node
            # nir.Conv2d infers the exact output shape (C_out, N_x, N_y) from the
            # padding/stride/dilation, so read it back rather than assuming SAME.
            cur_shape = tuple(
                int(d) for d in np.asarray(conv_node.output_type["output"])
            )

        elif isinstance(layer, SumPool):
            ksize = np.atleast_1d(np.asarray(layer.window_shape)).astype(int)
            stride = np.atleast_1d(np.asarray(layer.strides)).astype(int)
            if ksize.size == 1:
                ksize = np.array([int(ksize[0])] * 2)
            if stride.size == 1:
                stride = np.array([int(stride[0])] * 2)
            ch, h, w = cur_shape
            if str(layer.padding).upper() == "SAME":
                # SAME: output = ceil(in / stride); record the explicit symmetric
                # NIR pad amount that realises that output size.
                out_h = -(-h // int(stride[0]))
                out_w = -(-w // int(stride[1]))
                # Total pad each spatial dim needs to reach the SAME output size;
                # stored as-is so a non-zero value flags SAME on re-import (spyx
                # SumPool models only VALID / SAME, not per-side pad amounts).
                pad_h = max(0, (out_h - 1) * int(stride[0]) + int(ksize[0]) - h)
                pad_w = max(0, (out_w - 1) * int(stride[1]) + int(ksize[1]) - w)
                padding = np.array([pad_h, pad_w])
                cur_shape = (ch, out_h, out_w)
            else:  # VALID pooling shrinks the (channels-first) spatial dims.
                padding = np.array([0, 0])
                cur_shape = (
                    ch,
                    (h - int(ksize[0])) // int(stride[0]) + 1,
                    (w - int(ksize[1])) // int(stride[1]) + 1,
                )
            nodes[node_key] = nir.SumPool2d(
                kernel_size=ksize,
                stride=stride,
                padding=padding,
            )

        elif isinstance(layer, (ActivityRegularization, nnx.Dropout)):
            # Training-time helpers that pass their input through at inference,
            # so leaving them out does not change the exported network.
            continue

        elif isinstance(layer, IF):
            # nir.IF requires array-valued r / v_threshold shaped to the layer.
            # cur_shape carries spatial dims when the neuron follows a conv.
            # dv/dt = r * I, so r = 1 / dt adds the input unscaled each step.
            nodes[node_key] = nir.IF(
                r=np.full(cur_shape, 1 / dt, dtype=np.float32),
                v_threshold=_spyx_param_to_nir(layer.threshold, cur_shape),
            )

        elif isinstance(layer, LIF):
            beta = _spyx_param_to_nir(layer.beta[...], cur_shape)
            tau = dt / (1 - beta)
            nodes[node_key] = nir.LIF(
                tau=tau,
                v_threshold=_spyx_param_to_nir(layer.threshold, cur_shape),
                v_leak=np.zeros(cur_shape, dtype=np.float32),
                r=_input_gain(tau, dt),
            )

        elif isinstance(layer, CuBaLIF):
            alpha = _spyx_param_to_nir(layer.alpha[...], cur_shape)
            beta = _spyx_param_to_nir(layer.beta[...], cur_shape)
            tau_mem, tau_syn = dt / (1 - beta), dt / (1 - alpha)
            nodes[node_key] = nir.CubaLIF(
                tau_mem=tau_mem,
                tau_syn=tau_syn,
                v_threshold=_spyx_param_to_nir(layer.threshold, cur_shape),
                v_leak=np.zeros(cur_shape, dtype=np.float32),
                r=_input_gain(tau_mem, dt),
                w_in=_input_gain(tau_syn, dt),
            )

        elif isinstance(layer, (RIF, RLIF, RCuBaLIF)):
            nodes[node_key] = _spyx_recurrent_to_nirgraph(layer, node_key, dt)

        elif isinstance(layer, PSU_LIF):
            # PSU_LIF is a *reset-free* leaky integrator followed by a threshold:
            #   V_t = clip(beta) * V_{t-1} + x_t ,   s_t = (V_t > threshold).
            # NIR has no single reset-free spiking primitive: nir.LIF (and IF)
            # always subtract / clamp on spike, so mapping to LIF would inject a
            # reset PSU_LIF does not have. Instead we export the exact two-part
            # decomposition NIR *can* represent faithfully:
            #   nir.LI       -- the reset-free linear membrane (tau=dt/(1-beta),
            #                   v_leak=0, r=tau/dt), same as to PSU_LIF's recurrence;
            #   nir.Threshold-- the pointwise spike rule s = (V > threshold),
            #                   matching the heaviside forward of the surrogate.
            # This pair round-trips back into a single PSU_LIF (see _build_model)
            # and carries no reset-semantics gap.
            beta = np.clip(_spyx_param_to_nir(layer.beta[...], cur_shape), 0.0, 1.0)
            thr_key = f"{node_key}_threshold"
            tau = dt / (1 - beta)
            nodes[node_key] = nir.LI(
                tau=tau,
                r=_input_gain(tau, dt),
                v_leak=np.zeros(cur_shape, dtype=np.float32),
            )
            nodes[thr_key] = nir.Threshold(
                threshold=_spyx_param_to_nir(layer.threshold, cur_shape),
            )
            edges.append((prev_node, node_key))
            prev_node = thr_key
            edges.append((node_key, thr_key))
            # cur_shape unchanged: the threshold preserves the tensor shape.
            continue

        elif isinstance(layer, ResonateFire):
            # ResonateFire is a complex resonate-and-fire oscillator whose pole is
            #   a = exp(dt * (-lambda + i*omega)),  z_t = a * z_{t-1} + x_t.
            # NIR has no complex / oscillatory / resonate-and-fire primitive; all
            # of its neuron nodes carry real-valued state, so the imaginary
            # rotation (the "resonate") cannot be represented without discarding
            # the oscillation entirely -- which would be a faked mapping. We
            # therefore refuse rather than silently degrade to a real leak.
            raise NotImplementedError(
                "ResonateFire has no faithful NIR representation: NIR defines no "
                "complex / oscillatory / resonate-and-fire primitive, so the "
                "complex pole a = exp(dt*(-lambda + i*omega)) cannot be exported "
                "without discarding the oscillatory (imaginary) dynamics. Export "
                "of ResonateFire to NIR is intentionally unsupported."
            )

        elif isinstance(layer, Flatten):
            # spyx.nn.Flatten collapses every non-batch dim; NIR shapes have no
            # batch axis, so flatten the whole per-sample shape (start_dim=0).
            nodes[node_key] = nir.Flatten(input_type=cur_shape, start_dim=0, end_dim=-1)
            cur_shape = (int(np.prod(cur_shape)),)

        else:
            # Skipping the layer would wire its predecessor straight to the next
            # node, so the returned graph would describe a different network.
            raise NotImplementedError(
                f"Layer {i} ({type(layer).__name__}) has no NIR export mapping, "
                "so the exported graph would not describe this model. Remove "
                "the layer or replace it with a supported one before exporting."
            )

        edges.append((prev_node, node_key))
        prev_node = node_key

    edges.append((prev_node, "output"))

    return nir.NIRGraph(nodes, edges)
