import numpy as np


def compute_si_sdr(reference, estimate):
    """Calcule le SI-SDR entre une source de référence et une estimation."""

    reference = np.asarray(reference, dtype=np.float64)
    estimate = np.asarray(estimate, dtype=np.float64)

    if reference.shape != estimate.shape:
        raise ValueError("Les deux signaux doivent avoir la même taille.")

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

    return float(
        10 * np.log10(
            (target_energy + 1e-12) /
            (noise_energy + 1e-12)
        )
    )


def align_sources(original, estimated):
    """
    Aligne les sources estimées avec les sources originales.
    FastICA peut inverser l'ordre des sources.
    """

    original = np.asarray(original, dtype=np.float64)
    estimated = np.asarray(estimated, dtype=np.float64)

    if original.shape != estimated.shape:
        raise ValueError("Les sources originales et estimées doivent avoir la même taille.")

    direct = (
        compute_si_sdr(original[:, 0], estimated[:, 0])
        + compute_si_sdr(original[:, 1], estimated[:, 1])
    )

    swapped = (
        compute_si_sdr(original[:, 0], estimated[:, 1])
        + compute_si_sdr(original[:, 1], estimated[:, 0])
    )

    if swapped > direct:
        estimated = estimated[:, [1, 0]]

    return estimated


def compute_bss_metrics(original, estimate, source_index=0):
    """
    Calcule SI-SDR, SDR, SIR et SAR pour une source estimée.
    """

    original = np.asarray(original, dtype=np.float64)
    estimate = np.asarray(estimate, dtype=np.float64)

    if original.shape[0] != estimate.shape[0]:
        raise ValueError("Les signaux doivent avoir la même longueur.")

    if source_index not in (0, 1):
        raise ValueError("source_index doit être 0 ou 1.")

    S = original - np.mean(original, axis=0, keepdims=True)
    y = estimate - np.mean(estimate)

    coefficients, _, _, _ = np.linalg.lstsq(S, y, rcond=None)

    other_index = 1 - source_index

    target = coefficients[source_index] * S[:, source_index]
    interference = coefficients[other_index] * S[:, other_index]
    artifacts = y - target - interference

    target_energy = np.sum(target ** 2)
    interference_energy = np.sum(interference ** 2)
    artifacts_energy = np.sum(artifacts ** 2)

    eps = 1e-12

    sdr = 10 * np.log10(
        (target_energy + eps) /
        (interference_energy + artifacts_energy + eps)
    )

    sir = 10 * np.log10(
        (target_energy + eps) /
        (interference_energy + eps)
    )

    sar = 10 * np.log10(
        (target_energy + interference_energy + eps) /
        (artifacts_energy + eps)
    )

    si_sdr = compute_si_sdr(
        original[:, source_index],
        estimate
    )

    return {
        "SI-SDR": si_sdr,
        "SDR": float(sdr),
        "SIR": float(sir),
        "SAR": float(sar)
    }