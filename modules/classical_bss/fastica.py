import numpy as np
from sklearn.decomposition import FastICA


def run_fastica(observations, max_iter=1000, tol=1e-4):
    """
    Separate two mixed audio signals using FastICA.

    Parameters
    ----------
    observations : ndarray
        Mixtures with shape (n_samples, n_channels).

    Returns
    -------
    estimated_sources : ndarray
        Estimated sources with shape (n_samples, n_sources).
    model : FastICA
        Trained FastICA model.
    """

    X = np.asarray(observations, dtype=np.float64)

    if X.ndim != 2 or X.shape[1] != 2:
        raise ValueError("FastICA requires exactly two observation channels.")

    if not np.all(np.isfinite(X)):
        raise ValueError("Observations contain invalid values.")

    if np.linalg.matrix_rank(X - X.mean(axis=0)) < 2:
        raise ValueError("The observations do not have sufficient rank.")

    model = FastICA(
        n_components=2,
        algorithm="parallel",
        whiten="unit-variance",
        max_iter=max_iter,
        tol=tol,
        random_state=42
    )

    estimated_sources = model.fit_transform(X)

    return estimated_sources, model


def compute_si_sdr(reference, estimate):
    """
    Compute Scale-Invariant Signal-to-Distortion Ratio.
    """

    reference = np.asarray(reference, dtype=np.float64)
    estimate = np.asarray(estimate, dtype=np.float64)

    reference = reference - np.mean(reference)
    estimate = estimate - np.mean(estimate)

    reference_energy = np.sum(reference ** 2)

    if reference_energy < 1e-12:
        return float("-inf")

    alpha = np.dot(estimate, reference) / reference_energy

    target = alpha * reference
    noise = estimate - target

    target_energy = np.sum(target ** 2)
    noise_energy = np.sum(noise ** 2)

    si_sdr = 10 * np.log10(
        (target_energy + 1e-12) /
        (noise_energy + 1e-12)
    )

    return float(si_sdr)


def evaluate_fastica(original_sources, estimated_sources):
    """
    Evaluate both possible source assignments.
    """

    S = np.asarray(original_sources)
    Shat = np.asarray(estimated_sources)

    scores_direct = [
        compute_si_sdr(S[:, 0], Shat[:, 0]),
        compute_si_sdr(S[:, 1], Shat[:, 1])
    ]

    scores_swapped = [
        compute_si_sdr(S[:, 0], Shat[:, 1]),
        compute_si_sdr(S[:, 1], Shat[:, 0])
    ]

    if sum(scores_swapped) > sum(scores_direct):
        return Shat[:, [1, 0]], scores_swapped

    return Shat, scores_direct