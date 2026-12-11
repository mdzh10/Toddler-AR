"""Frozen 183-feature accelerometer representation for toddler HAR.

The first 124 features retain the structure of the legacy MATLAB pipeline,
adapted to an explicit sampling rate.  The final 59 features add robust
intensity, jerk, periodicity, wavelet, and orientation-dynamics summaries.
All public extraction functions return finite float64 values in a fixed order.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np
import pywt
from scipy import signal, stats


EPS = np.finfo(np.float64).eps
AXES = ("X", "Y", "Z")
CHANNELS = ("X", "Y", "Z", "VM")


@dataclass(frozen=True)
class FeatureSpec:
    index: int
    name: str
    source_set: str
    family: str
    signal: str
    formula: str
    units: str
    parameters: str
    legacy_alias: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _safe(value: float) -> float:
    value = float(value)
    return value if np.isfinite(value) else 0.0


def _sample_std(x: np.ndarray) -> float:
    return _safe(np.std(x, ddof=1)) if len(x) > 1 else 0.0


def _iqr(x: np.ndarray) -> float:
    return _safe(np.percentile(x, 75) - np.percentile(x, 25))


def _median_filter_residual(x: np.ndarray) -> np.ndarray:
    kernel = min(11, len(x) if len(x) % 2 else len(x) - 1)
    if kernel < 3:
        return x - np.mean(x)
    return x - signal.medfilt(x, kernel_size=kernel)


def _time_features(x: np.ndarray) -> list[float]:
    rms = np.sqrt(np.mean(x * x))
    peak = np.max(np.abs(x))
    signal_power = np.mean(x * x)
    residual = _median_filter_residual(x)
    noise_power = np.mean(residual * residual)
    snr = 10.0 * np.log10((signal_power + EPS) / (noise_power + EPS))

    spectrum = np.abs(np.fft.rfft(x))
    non_dc = spectrum[1:]
    if len(non_dc) == 0 or np.max(non_dc) <= EPS:
        thd = 0.0
    else:
        strongest = np.sort(non_dc)[-min(5, len(non_dc)) :]
        fundamental = strongest[-1]
        thd = np.sqrt(np.sum(strongest[:-1] ** 2)) / (fundamental + EPS)
    sinad = 10.0 * np.log10(
        (signal_power + EPS) / (noise_power + thd * thd + EPS)
    )
    mean_abs = np.mean(np.abs(x))
    crest = peak / (rms + EPS)
    clearance = peak / (np.mean(np.sqrt(np.abs(x))) ** 2 + EPS)
    impulse = peak / (mean_abs + EPS)
    shape = rms / (mean_abs + EPS)
    return [_safe(v) for v in (rms, peak, snr, thd, sinad, crest, clearance, impulse, shape)]


def _frequency_features(x: np.ndarray, fs: float) -> list[float]:
    freq, psd = signal.periodogram(x, fs=fs, detrend="constant", scaling="density")
    total = np.sum(psd)
    if total <= EPS:
        return [0.0] * 5
    mean_frequency = np.sum(freq * psd) / total
    cumulative = np.cumsum(psd)
    median_frequency = freq[min(np.searchsorted(cumulative, 0.5 * total), len(freq) - 1)]
    lo = freq[min(np.searchsorted(cumulative, 0.005 * total), len(freq) - 1)]
    hi = freq[min(np.searchsorted(cumulative, 0.995 * total), len(freq) - 1)]
    occupied_bandwidth = hi - lo
    half_power = psd >= (0.5 * np.max(psd))
    power_bandwidth = (
        freq[np.flatnonzero(half_power)[-1]] - freq[np.flatnonzero(half_power)[0]]
        if np.any(half_power)
        else 0.0
    )
    band_power = np.trapz(psd, freq) if len(freq) > 1 else 0.0
    return [_safe(v) for v in (mean_frequency, median_frequency, occupied_bandwidth, power_bandwidth, band_power)]


def _distribution_features(x: np.ndarray) -> list[float]:
    if np.ptp(x) <= EPS:
        skewness, kurtosis = 0.0, 0.0
    else:
        skewness = stats.skew(x, bias=False)
        kurtosis = stats.kurtosis(x, fisher=False, bias=False)
    return [
        _safe(np.mean(x)),
        _sample_std(x),
        _safe(skewness),
        _safe(kurtosis),
        _safe(np.min(x)),
        _safe(np.median(x)),
        _safe(np.max(x)),
    ]


def _inclinations(data: np.ndarray) -> np.ndarray:
    x, y, z = data.T
    return np.column_stack(
        (
            np.arctan2(x, np.sqrt(y * y + z * z)),
            np.arctan2(y, np.sqrt(x * x + z * z)),
            np.arctan2(z, np.sqrt(x * x + y * y)),
        )
    )


def _legacy_xcorr_mean(a: np.ndarray, b: np.ndarray) -> float:
    """Mean unnormalised full-lag xcorr, matching mean(xcorr(...)) in MATLAB."""

    return _safe(np.mean(signal.correlate(a, b, mode="full", method="fft")))


def _single_sided_amplitude(x: np.ndarray) -> np.ndarray:
    amplitude = np.abs(np.fft.rfft(x)) / len(x)
    if len(amplitude) > 2:
        amplitude[1:-1] *= 2.0
    return amplitude


def _spectral_entropy(x: np.ndarray) -> float:
    power = np.abs(np.fft.rfft(x - np.mean(x))) ** 2
    power = power[1:]
    total = np.sum(power)
    if len(power) < 2 or total <= EPS:
        return 0.0
    probability = power / total
    return _safe(-np.sum(probability * np.log(probability + EPS)) / np.log(len(probability)))


def _dominant_frequency(x: np.ndarray, fs: float) -> float:
    power = np.abs(np.fft.rfft(x - np.mean(x))) ** 2
    freq = np.fft.rfftfreq(len(x), d=1.0 / fs)
    if len(power) <= 1 or np.max(power[1:]) <= EPS:
        return 0.0
    return _safe(freq[1 + int(np.argmax(power[1:]))])


def _autocorr_peak(x: np.ndarray, fs: float) -> float:
    centered = x - np.mean(x)
    denom = np.dot(centered, centered)
    if denom <= EPS or len(x) < 4:
        return 0.0
    ac = signal.correlate(centered, centered, mode="full", method="fft")[len(x) - 1 :]
    ac = ac / (ac[0] + EPS)
    min_lag = max(1, int(round(fs / 10.0)))
    max_lag = min(len(ac) - 1, int(round(fs / 0.25)))
    if max_lag < min_lag:
        return 0.0
    peaks, _ = signal.find_peaks(ac[min_lag : max_lag + 1])
    if not len(peaks):
        return _safe(max(0.0, np.max(ac[min_lag : max_lag + 1])))
    return _safe(max(0.0, np.max(ac[min_lag + peaks])))


def _high_pass_component(vm: np.ndarray, fs: float) -> np.ndarray:
    if len(vm) < 10:
        return vm - np.mean(vm)
    sos = signal.butter(4, 0.2, btype="highpass", fs=fs, output="sos")
    padlen = min(3 * (2 * len(sos) + 1), len(vm) - 1)
    return signal.sosfiltfilt(sos, vm, padlen=padlen)


def _wavelet_features(vm: np.ndarray) -> list[float]:
    wavelet = pywt.Wavelet("db4")
    # Three decomposition levels require at least 56 samples for db4 without
    # boundary-only coefficients. Reflect-padding the 1 s / 50 sample case
    # keeps the feature definition fixed across all candidate contexts.
    if len(vm) < 56:
        vm = np.pad(vm, (0, 56 - len(vm)), mode="reflect")
    coeffs = pywt.wavedec(vm, wavelet, level=3, mode="symmetric")
    approx = coeffs[0]
    details = list(reversed(coeffs[1:]))  # D1, D2, D3
    energies = [float(np.sum(c * c)) for c in details]
    approx_energy = float(np.sum(approx * approx))
    all_energies = np.asarray(energies + [approx_energy], dtype=float)
    total = np.sum(all_energies)
    if total <= EPS:
        return [0.0] * 5
    relative = all_energies / total
    entropy = -np.sum(relative * np.log(relative + EPS)) / np.log(4.0)
    return [_safe(v) for v in (*relative, entropy)]


def extract_features_183(window: np.ndarray, fs: float = 50.0) -> np.ndarray:
    """Extract the frozen 183 features from one N-by-3 acceleration window."""

    data = np.asarray(window, dtype=np.float64)
    if data.ndim != 2 or data.shape[1] != 3:
        raise ValueError(f"Expected shape (N, 3), got {data.shape}")
    if len(data) < 8:
        raise ValueError("At least 8 samples are required")
    if fs <= 0 or not np.isfinite(data).all():
        raise ValueError("Sampling rate and all acceleration values must be finite")

    axes = [data[:, i] for i in range(3)]
    vm = np.linalg.norm(data, axis=1)
    channels = axes + [vm]
    values: list[float] = []

    # Legacy 124: 27 time + 15 frequency + 82 custom.
    for axis in axes:
        values.extend(_time_features(axis))
    for axis in axes:
        values.extend(_frequency_features(axis, fs))
    for channel in channels:
        values.extend(_distribution_features(channel))

    inclinations = _inclinations(data)
    values.extend(_safe(np.median(inclinations[:, i])) for i in range(3))
    values.extend(_legacy_xcorr_mean(axes[i], axes[i]) for i in range(3))
    values.extend(
        _legacy_xcorr_mean(axes[i], axes[j]) for i, j in ((0, 1), (0, 2), (1, 2))
    )

    amplitudes = [_single_sided_amplitude(axis) for axis in axes]
    for amplitude in amplitudes:
        values.extend(
            (
                _safe(np.mean(amplitude)),
                _sample_std(amplitude),
                _safe(np.min(amplitude)),
                _safe(np.median(amplitude)),
                _safe(np.max(amplitude)),
            )
        )
    # Ten equal-width 0..Nyquist bins, expressed as summed one-sided amplitude.
    bin_edges = np.linspace(0.0, fs / 2.0, 11)
    freq = np.fft.rfftfreq(len(data), d=1.0 / fs)
    for axis_index, amplitude in enumerate(amplitudes):
        for bin_index in range(10):
            if bin_index == 9:
                mask = (freq >= bin_edges[bin_index]) & (freq <= bin_edges[bin_index + 1])
            else:
                mask = (freq >= bin_edges[bin_index]) & (freq < bin_edges[bin_index + 1])
            values.append(_safe(np.sum(amplitude[mask])))

    # Added 59.
    enmo = np.maximum(vm - 1.0, 0.0)
    values.extend((_safe(np.mean(enmo)), _sample_std(enmo), _safe(np.median(enmo)), _iqr(enmo)))
    values.append(_safe(np.mean(np.abs(vm - np.mean(vm)))))
    body = data - np.mean(data, axis=0, keepdims=True)
    values.append(_safe(np.mean(np.sum(np.abs(body), axis=1))))
    hfen = _high_pass_component(vm, fs)
    values.append(_safe(np.mean(np.abs(hfen))))
    values.append(_safe(np.sqrt(np.mean((vm - np.mean(vm)) ** 2))))

    jerk_channels = [np.diff(channel) * fs for channel in channels]
    for jerk in jerk_channels:
        values.extend(
            (
                _safe(np.mean(np.abs(jerk))),
                _sample_std(jerk),
                _safe(np.sqrt(np.mean(jerk * jerk))),
                _iqr(jerk),
                _safe(np.percentile(np.abs(jerk), 95)),
            )
        )
    for channel in channels:
        values.extend(
            (
                _dominant_frequency(channel, fs),
                _spectral_entropy(channel),
                _autocorr_peak(channel, fs),
            )
        )
    for channel in channels:
        values.extend((_safe(np.percentile(channel, 10)), _safe(np.percentile(channel, 90))))
    values.extend(_wavelet_features(vm))
    for index in range(3):
        values.extend((_sample_std(inclinations[:, index]), _safe(np.ptp(inclinations[:, index]))))

    result = np.asarray(values, dtype=np.float64)
    if result.shape != (183,):
        raise RuntimeError(f"Feature implementation produced {len(result)} values, expected 183")
    if not np.isfinite(result).all():
        raise RuntimeError("Feature implementation produced nonfinite values")
    return result


def feature_specs(fs: float = 50.0) -> tuple[FeatureSpec, ...]:
    """Return the authoritative ordered dictionary for all 183 features."""

    rows: list[FeatureSpec] = []

    def add(name: str, source: str, family: str, sig: str, formula: str, units: str,
            parameters: str = "", legacy_alias: str = "") -> None:
        rows.append(FeatureSpec(len(rows) + 1, name, source, family, sig, formula, units,
                                parameters, legacy_alias))

    time_defs = (
        ("RMS", "sqrt(mean(x^2))", "g"),
        ("PeakValue", "max(abs(x))", "g"),
        ("SNR", "10 log10(mean(x^2)/mean((x-median_filter(x))^2))", "dB"),
        ("THD", "RMS of four next-strongest non-DC FFT components / strongest component", "ratio"),
        ("SINAD", "10 log10(signal_power/(residual_power+THD^2))", "dB"),
        ("CrestFactor", "peak/RMS", "ratio"),
        ("ClearanceFactor", "peak/mean(sqrt(abs(x)))^2", "ratio"),
        ("ImpulseFactor", "peak/mean(abs(x))", "ratio"),
        ("ShapeFactor", "RMS/mean(abs(x))", "ratio"),
    )
    for axis in AXES:
        for label, formula, units in time_defs:
            add(f"{axis}_{label}", "legacy_124", "time", axis, formula, units,
                "median-filter kernel=min(11, largest odd <= N); eps=float64")

    freq_defs = (
        ("MeanFrequency", "sum(f*PSD)/sum(PSD)", "Hz"),
        ("MedianFrequency", "frequency at 50% cumulative PSD", "Hz"),
        ("OccupiedBandwidth", "f_99.5% - f_0.5% cumulative PSD", "Hz"),
        ("PowerBandwidth", "span where periodogram PSD >= 50% of peak PSD", "Hz"),
        ("BandPower", "integral of periodogram PSD over 0..Nyquist", "g^2"),
    )
    for axis in AXES:
        for label, formula, units in freq_defs:
            add(f"{axis}_{label}", "legacy_124", "frequency", axis, formula, units,
                f"periodogram; fs={fs:g} Hz; detrend=constant")

    stat_defs = (
        ("Mean", "mean(x)", "g"), ("Std", "sample std(x), ddof=1", "g"),
        ("Skewness", "bias-corrected skewness(x)", "ratio"),
        ("Kurtosis", "bias-corrected Pearson kurtosis(x)", "ratio"),
        ("Min", "min(x)", "g"), ("Median", "median(x)", "g"),
        ("Max", "max(x)", "g"),
    )
    for channel in CHANNELS:
        for label, formula, units in stat_defs:
            add(f"{channel}_{label}", "legacy_124", "statistical", channel, formula, units)

    orientation = (
        ("Inclination_X", "median(atan2(X,sqrt(Y^2+Z^2)))", "pitch"),
        ("Inclination_Y", "median(atan2(Y,sqrt(X^2+Z^2)))", "yaw"),
        ("Inclination_Z", "median(atan2(Z,sqrt(X^2+Y^2)))", "roll"),
    )
    for name, formula, alias in orientation:
        add(name, "legacy_124", "orientation", name[-1], formula, "radian",
            "acceleration inclination; not heading", alias)

    for axis in AXES:
        add(f"LegacyMeanXcorr_{axis}_{axis}", "legacy_124", "correlation", axis,
            f"mean(full unnormalised xcorr({axis},{axis}))", "g^2",
            "preserves MATLAB mean(xcorr) definition")
    for left, right in (("X", "Y"), ("X", "Z"), ("Y", "Z")):
        add(f"LegacyMeanXcorr_{left}_{right}", "legacy_124", "correlation",
            f"{left},{right}", f"mean(full unnormalised xcorr({left},{right}))", "g^2",
            "preserves MATLAB mean(xcorr) definition")

    for axis in AXES:
        for label, formula in (
            ("Mean", "mean(A)"), ("Std", "sample std(A), ddof=1"),
            ("Min", "min(A)"), ("Median", "median(A)"), ("Max", "max(A)"),
        ):
            add(f"FFTAmplitude_{axis}_{label}", "legacy_124", "fft_summary", axis,
                formula, "g", "A=single-sided FFT amplitude over 0..Nyquist")
    edges = np.linspace(0.0, fs / 2.0, 11)
    for axis in AXES:
        for index in range(10):
            close = "]" if index == 9 else ")"
            add(f"FFTAmplitudeBin{index + 1:02d}_{axis}", "legacy_124", "fft_bin", axis,
                "sum(single-sided FFT amplitudes in bin)", "g",
                f"[{edges[index]:g},{edges[index + 1]:g}{close} Hz; fs={fs:g} Hz")

    for name, formula, units in (
        ("ENMO_Mean", "mean(max(VM-1g,0))", "g"),
        ("ENMO_Std", "sample std(max(VM-1g,0))", "g"),
        ("ENMO_Median", "median(max(VM-1g,0))", "g"),
        ("ENMO_IQR", "P75-P25 of max(VM-1g,0)", "g"),
        ("VM_MAD", "mean(abs(VM-mean(VM)))", "g"),
        ("Body_SMA", "mean(abs(X-Xbar)+abs(Y-Ybar)+abs(Z-Zbar))", "g"),
        ("HFEN_Mean", "mean(abs(4th-order 0.2-Hz high-pass VM))", "g"),
        ("DynamicVM_RMS", "sqrt(mean((VM-mean(VM))^2))", "g"),
    ):
        add(name, "added_59", "dynamic_intensity", "VM/XYZ", formula, units,
            f"fs={fs:g} Hz; ENMO assumes acceleration in g")

    for channel in CHANNELS:
        for label, formula in (
            ("MeanAbs", "mean(abs(j))"), ("Std", "sample std(j)"),
            ("RMS", "sqrt(mean(j^2))"), ("IQR", "P75(j)-P25(j)"),
            ("AbsP95", "P95(abs(j))"),
        ):
            add(f"Jerk_{channel}_{label}", "added_59", "jerk", channel, formula, "g/s",
                f"j=first difference*{fs:g} Hz")

    for channel in CHANNELS:
        add(f"DominantFrequency_{channel}", "added_59", "periodicity", channel,
            "frequency of maximum non-DC demeaned FFT power", "Hz", f"fs={fs:g} Hz")
        add(f"SpectralEntropy_{channel}", "added_59", "periodicity", channel,
            "Shannon entropy of non-DC power / log(number of bins)", "normalized ratio")
        add(f"AutocorrPeak_{channel}", "added_59", "periodicity", channel,
            "maximum positive normalized autocorrelation peak", "ratio",
            "lag search 0.1..min(4 s, window-1 sample)")

    for channel in CHANNELS:
        add(f"{channel}_P10", "added_59", "robust_distribution", channel, "10th percentile", "g")
        add(f"{channel}_P90", "added_59", "robust_distribution", channel, "90th percentile", "g")

    for name, formula in (
        ("Wavelet_VM_D1_RelEnergy", "energy(D1)/total wavelet energy"),
        ("Wavelet_VM_D2_RelEnergy", "energy(D2)/total wavelet energy"),
        ("Wavelet_VM_D3_RelEnergy", "energy(D3)/total wavelet energy"),
        ("Wavelet_VM_A3_RelEnergy", "energy(A3)/total wavelet energy"),
        ("Wavelet_VM_Entropy", "entropy of D1,D2,D3,A3 relative energies / log(4)"),
    ):
        add(name, "added_59", "wavelet", "VM", formula, "normalized ratio",
            "db4; level=3; symmetric extension; reflect-pad to 56 samples if needed")

    for axis in AXES:
        for label, formula in (("Std", "sample std(theta)"), ("Range", "max(theta)-min(theta)")):
            add(f"InclinationDynamics_{axis}_{label}", "added_59", "orientation_dynamics", axis,
                formula, "radian", f"theta uses same Inclination_{axis} sample formula")

    if len(rows) != 183 or len({row.name for row in rows}) != 183:
        raise RuntimeError("Feature dictionary must contain 183 unique names")
    return tuple(rows)


def feature_names(fs: float = 50.0) -> tuple[str, ...]:
    return tuple(spec.name for spec in feature_specs(fs))


def extract_feature_matrix(windows: Iterable[np.ndarray], fs: float = 50.0) -> np.ndarray:
    return np.vstack([extract_features_183(window, fs) for window in windows])
