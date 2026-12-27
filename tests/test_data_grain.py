import itertools
import pathlib
import subprocess
import sys
import tempfile

import jax.numpy as jnp
import numpy as np

from spyx import data


def test_rate_code_transform():
    sample_T = 10
    max_r = 1.0
    transform = data.RateCode(sample_T=sample_T, max_r=max_r)

    # Input image (2, 2)
    obs = np.array([[0.5, 0.1], [0.9, 0.0]])
    record = {"obs": obs}

    new_record = transform.map(record)

    # Output should be packed bits
    # packed shape: (ceil(sample_T/8), 2, 2)
    expected_packed_T = (sample_T + 7) // 8
    assert new_record["obs"].shape == (expected_packed_T, 2, 2)
    assert new_record["obs"].dtype == np.uint8


def test_shift_augment_transform():
    transform = data.ShiftAugment(max_shift=2, axes=(0, 1))

    # (H, W) = (4, 4)
    obs = np.random.rand(4, 4)
    record = {"obs": obs.copy()}

    new_record = transform.map(record)

    # Shape should be same
    assert new_record["obs"].shape == (4, 4)
    # Values should be different (most likely, but random)
    # We just check it ran without error for now as verification of shift logic
    # is usually visual or statistical.


def test_angle_code_transform():
    neuron_count = 8
    transform = data.AngleCode(neuron_count=neuron_count, min_val=0, max_val=1)

    obs = np.array([0.0, 0.5, 1.0])  # 3 elements
    record = {"obs": obs}

    new_record = transform.map(record)

    # Output should be (3, 8) one-hot
    assert new_record["obs"].shape == (3, 8)
    # Based on refined Spyx behavior:
    # 0.0 maps to index 0
    # 0.5 maps to index 3
    # 1.0 maps to index 7
    assert new_record["obs"][0, 0] == 1
    assert new_record["obs"][1, 3] == 1
    assert new_record["obs"][2, 7] == 1
    # Check that everything has exactly one spike
    assert np.all(np.sum(new_record["obs"], axis=-1) == 1)


def test_angle_code_uses_every_channel():
    """Values spread over [min_val, max_val) reach every channel.

    With ``neuron_count`` edges on [min_val, max_val], the last channel only
    fired for ``x == max_val``; the range is now split into ``neuron_count``
    equal bins, for the functional encoder and the Grain transform alike.
    """
    neuron_count = 4
    obs = np.linspace(0.0, 1.0, 1000, endpoint=False)

    fn_onehot = np.asarray(data.angle_code(neuron_count, 0.0, 1.0)(jnp.asarray(obs)))
    transform = data.AngleCode(neuron_count=neuron_count, min_val=0.0, max_val=1.0)
    grain_onehot = transform.map({"obs": obs.copy()})["obs"]

    for onehot in (fn_onehot, grain_onehot):
        counts = onehot.sum(axis=0)
        assert np.all(counts > 0), counts
        # Equal-width bins: each channel gets about a quarter of the values.
        assert np.all(np.abs(counts - len(obs) / neuron_count) <= 1), counts
    np.testing.assert_array_equal(fn_onehot, grain_onehot)


# ---------------------------------------------------------------------------
# Latency / time-to-first-spike encoding (issue #21)
# ---------------------------------------------------------------------------


def test_latency_code_functional_bright_fires_early():
    T = 8
    encoder = data.latency_code(num_steps=T, threshold=-1.0)  # disable silencing
    x = jnp.array([1.0, 0.5, 0.1])  # bright / mid / dim
    spikes = encoder(x)  # [T, C]
    assert spikes.shape == (T, 3)
    assert spikes.dtype == jnp.uint8
    # Every unit fires exactly once (no silencing with threshold < 0).
    assert jnp.all(jnp.sum(spikes, axis=0) == 1)
    # Brighter input fires earlier.
    times = jnp.argmax(spikes, axis=0)
    assert int(times[0]) == 0  # 1.0 -> t=0
    assert int(times[0]) < int(times[1])  # 1.0 before 0.5
    assert int(times[1]) < int(times[2])  # 0.5 before 0.1


def test_latency_code_threshold_silences_subthreshold_units():
    encoder = data.latency_code(num_steps=8, threshold=0.2)
    x = jnp.array([0.1, 0.3])
    spikes = encoder(x)
    # Below-threshold unit never fires, above-threshold unit fires once.
    assert int(jnp.sum(spikes[:, 0])) == 0
    assert int(jnp.sum(spikes[:, 1])) == 1


def test_latency_code_grain_transform():
    transform = data.LatencyCode(sample_T=8, threshold=-1.0)  # disable silencing
    obs = np.array([[1.0, 0.5], [0.1, 0.0]])
    new = transform.map({"obs": obs})
    # Packed bits along axis 0: ceil(8 / 8) = 1.
    assert new["obs"].shape == (1, 2, 2)
    assert new["obs"].dtype == np.uint8
    unpacked = np.unpackbits(new["obs"], axis=0)[:8]
    # One spike per unit.
    assert np.all(np.sum(unpacked, axis=0) == 1)
    # Brightest pixel (1.0) fires at t=0, dimmest (0.0) at t=7.
    assert unpacked[0, 0, 0] == 1
    assert unpacked[7, 1, 1] == 1


if __name__ == "__main__":
    try:
        test_rate_code_transform()
        print("RateCode transform test passed!")
    except Exception as e:
        print(f"RateCode transform test failed: {e}")
        import traceback

        traceback.print_exc()

    try:
        test_shift_augment_transform()
        print("ShiftAugment transform test passed!")
    except Exception as e:
        print(f"ShiftAugment transform test failed: {e}")
        import traceback

        traceback.print_exc()

    try:
        test_angle_code_transform()
        print("AngleCode transform test passed!")
    except Exception as e:
        print(f"AngleCode transform test failed: {e}")
        import traceback

        traceback.print_exc()


class _RangeSource:
    """Ten records whose label is their index."""

    def __len__(self):
        return 10

    def __getitem__(self, i):
        return {"obs": np.array([i]), "labels": i}


def _epoch(loader):
    # Bounded, so that a loader that never stops fails instead of hanging.
    return [b.labels.tolist() for b in itertools.islice(loader, 20)]


def test_grain_loader_epoch_is_finite():
    loader = data.GrainLoader(_RangeSource(), 4, shuffle=False, worker_count=0)
    expected = [[0, 1, 2, 3], [4, 5, 6, 7]]  # the partial batch is dropped
    assert _epoch(loader) == expected
    assert _epoch(loader) == expected


def test_grain_loader_reshuffles_each_epoch_reproducibly():
    def two_epochs():
        loader = data.GrainLoader(
            _RangeSource(), 5, shuffle=True, seed=0, worker_count=0
        )
        return _epoch(loader), _epoch(loader)

    first, second = two_epochs()
    assert sorted(sum(first, [])) == sorted(sum(second, [])) == list(range(10))
    assert first != second
    assert two_epochs() == (first, second)


def test_grain_loader_workers_need_no_absl_parsing():
    """The default uses worker processes; plain scripts never parse absl flags."""
    script = """
import numpy as np
from absl import flags
from spyx.data import GrainLoader

class Source:
    def __len__(self):
        return 10
    def __getitem__(self, i):
        return {"obs": np.array([i]), "labels": i}

if __name__ == "__main__":
    loader = GrainLoader(Source(), 2, shuffle=False, worker_count=2)
    assert [b.labels.tolist() for b in loader] == [[i, i + 1] for i in range(0, 10, 2)]
    assert not flags.FLAGS.is_parsed()  # the program's own flags are left alone
    flags.FLAGS(["prog", "--grain_enable_multiprocess_worker_profiling"])
    assert flags.FLAGS.grain_enable_multiprocess_worker_profiling
"""
    with tempfile.TemporaryDirectory() as folder:
        path = pathlib.Path(folder) / "plain_script.py"
        path.write_text(script)
        done = subprocess.run(
            [sys.executable, str(path)], capture_output=True, text=True, timeout=300
        )
    assert done.returncode == 0, done.stderr
