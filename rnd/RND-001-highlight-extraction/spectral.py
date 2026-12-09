"""Band-wise defocus with an explicit linear spectral-to-RGB projection."""

import numpy as np

from aperture import aperture_settings, geometric_psf


def prepare_spectral(bands, wavelengths_nm, radii_px, band_to_rgb):
    with np.errstate(over="ignore"):
        bands = np.ascontiguousarray(bands, dtype=np.float32)
        wavelengths = np.asarray(wavelengths_nm, dtype=np.float64)
        radii = np.asarray(radii_px, dtype=np.float64)
        matrix = np.ascontiguousarray(band_to_rgb, dtype=np.float32)
    if bands.ndim != 3 or not bands.size or not np.isfinite(bands).all():
        raise ValueError("Expected finite spectral samples with shape (height, width, bands)")
    count = bands.shape[-1]
    if (wavelengths.shape != (count,) or not np.isfinite(wavelengths).all()
            or np.any(wavelengths <= 0) or np.any(np.diff(wavelengths) <= 0)):
        raise ValueError("Expected positive, strictly increasing wavelengths matching the band count")
    if radii.shape != (count,):
        raise ValueError("Expected one defocus radius per spectral band")
    if matrix.shape != (count, 3) or not np.isfinite(matrix).all():
        raise ValueError("Expected a finite (bands, 3) spectral-to-RGB matrix")
    settings = tuple(aperture_settings(radius, 0, 0, 0) for radius in radii)
    return bands, settings, matrix


def render_spectral_cpu(bands, wavelengths_nm, radii_px, band_to_rgb):
    """Blur each integrated spectral band, then project its contribution to linear RGB."""
    bands, settings, matrix = prepare_spectral(bands, wavelengths_nm, radii_px, band_to_rgb)
    height, width, _ = bands.shape
    output = np.zeros((height, width, 3), dtype=np.float32)
    for band, setting in enumerate(settings):
        psf = geometric_psf(setting[0])
        half = setting[-1]
        padded = np.pad(bands[..., band], half)
        softened = np.zeros((height, width), dtype=np.float32)
        for row, col in zip(*np.nonzero(psf)):
            y, x = 2 * half - row, 2 * half - col
            softened += padded[y:y + height, x:x + width] * psf[row, col]
        output += softened[..., None] * matrix[band]
    return output
