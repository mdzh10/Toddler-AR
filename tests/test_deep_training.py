import numpy as np

from toddler_ar.deep_training import (
    EarlyStoppingState,
    assign_purity_stratum,
    balanced_class_weights,
    participant_macro_f1,
)


def test_early_stopping_excludes_warmup_and_requires_min_delta():
    state = EarlyStoppingState(patience=3, min_delta=0.01)
    assert state.update(0.50, epoch=1, count_patience=False)
    assert not state.update(0.505, epoch=2, count_patience=False)
    assert state.bad_epochs == 0
    for epoch in range(3, 6):
        assert not state.update(0.505, epoch=epoch, count_patience=True)
    assert state.should_stop


def test_participant_macro_f1_equal_weights_subjects():
    truth = np.array([0, 1, 0, 1, 0, 1])
    prediction = np.array([0, 1, 0, 0, 0, 0])
    subjects = np.array(["a", "a", "b", "b", "b", "b"])
    assert np.isclose(participant_macro_f1(truth, prediction, subjects), 2.0 / 3.0)


def test_balanced_weights_and_purity_bins():
    counts, weights = balanced_class_weights(
        np.array([0, 0, 1, 2, 3, 4]), classes=5
    )
    assert counts.tolist() == [2, 1, 1, 1, 1]
    assert np.isclose(weights.mean(), 1.0)
    strata = assign_purity_stratum(np.array([1.0, 0.95, 0.8, 0.6, 0.49]))
    assert strata.tolist() == ["100%", "90-<100%", "75-<90%", "50-<75%", "<50%"]
