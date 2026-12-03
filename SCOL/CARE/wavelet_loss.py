"""
Wavelet loss: MAE + MAE on the 2nd wavelet plane, both in units of the noise of the HIGH.

The 2nd plane of the 'a trous' wavelet transform keeps the structures at the scale of a spot and
removes most of the pixel noise and the slow background. A faint spot drawn by the network in the
background hides in the pixel noise of the HIGH (with a MAE it is almost free), but much less in the
wavelet plane, where it costs.

Each term is divided by the noise of the HIGH measured in its own domain, once, on the training set
(1.4826 x MAD): pixel noise on y - a2 (background removed), wavelet noise on the 2nd plane. The two
terms balance by themselves, whatever the camera, the intensities or the dataset: nothing to set.
At the noise floor, each term is about 0.8, so the loss is about 1.6.
"""

import numpy as np
import tensorflow as tf

_K1 = np.array([1, 4, 6, 4, 1], dtype=np.float32) / 16
_K2 = np.array([1, 0, 4, 0, 6, 0, 4, 0, 1], dtype=np.float32) / 16
_BORDER = 4   # support of the wavelet filter, not a setting: the wavelet plane is not reliable closer to the border


def _separable_conv(img, k):
    """Separable convolution of a (B, Y, X, 1) tensor with the 1D kernel k, mirror borders."""
    r = len(k) // 2
    x = tf.pad(img, [[0, 0], [r, r], [r, r], [0, 0]], mode="REFLECT")
    x = tf.nn.conv2d(x, tf.constant(k.reshape(-1, 1, 1, 1)), strides=1, padding="VALID")
    return tf.nn.conv2d(x, tf.constant(k.reshape(1, -1, 1, 1)), strides=1, padding="VALID")


def _approximations(img):
    """Smoothed images a1 and a2 of the 'a trous' transform (B3 spline). The 2nd wavelet plane is a1 - a2."""
    a1 = _separable_conv(img, _K1)
    return a1, _separable_conv(a1, _K2)


def _crop(a):
    return a[:, _BORDER:-_BORDER, _BORDER:-_BORDER, :]


def noise_scales(Y, n_max: int = 500, seed: int = 0) -> tuple:
    """
    Noise of the HIGH patches, measured once on the training set (1.4826 x MAD, NumPy).

    Args:
        Y (np.ndarray): HIGH patches, (N, Y, X) or (N, Y, X, C) (first channel used).
        n_max (int): number of patches drawn at random for the estimate.
        seed (int): random seed of the draw.

    Returns:
        tuple: noise in pixels (measured on y - a2, background removed) and on the 2nd wavelet plane.
    """
    from scipy.ndimage import convolve1d
    y = np.asarray(Y, dtype=np.float32)
    y = y[..., 0] if y.ndim == 4 else y
    y = y[np.random.default_rng(seed).choice(len(y), min(n_max, len(y)), replace=False)]
    smooth = lambda a, k: convolve1d(convolve1d(a, k, axis=1, mode="mirror"), k, axis=2, mode="mirror")
    a1 = smooth(y, _K1)
    a2 = smooth(a1, _K2)
    crop = lambda a: a[:, _BORDER:-_BORDER, _BORDER:-_BORDER].ravel()
    sigma = lambda v: float(1.4826 * np.median(np.abs(v - np.median(v))))
    return sigma(crop(y - a2)), sigma(crop(a1 - a2))


def loss_wavelet_auto(Y):
    """
    MAE + MAE on the 2nd wavelet plane, each divided by the HIGH noise measured in its own domain.

    Args:
        Y (np.ndarray): HIGH training patches, used once to measure the noise (nothing to set).

    Returns:
        function: Keras loss. Works with a Y of one channel (HIGH) or more (only the first one is read).
    """
    s_pix, s_w2 = noise_scales(Y)
    print(f"Wavelet loss: HIGH noise {s_pix:.2f} (pixels), {s_w2:.2f} (2nd wavelet plane)")

    def lw(y_true, y_pred):
        y = y_true[..., 0:1]
        a1, a2 = _approximations(y)
        p1, p2 = _approximations(y_pred)
        e_pix = tf.reduce_mean(tf.abs(y_pred - y)) / s_pix     # whole patch: the border stays constrained
        e_w2 = tf.reduce_mean(tf.abs(_crop((p1 - p2) - (a1 - a2)))) / s_w2
        return e_pix + e_w2
    return lw


def test_loss_wavelet(seed: int = 0):
    """
    Check the loss on a simulated batch, without training: it must run, be close to 1.6 for a perfect
    prediction, and be higher for a missed molecule, an invented spot and faint background dots.
    """
    rng = np.random.default_rng(seed)
    P, n = 64, 8
    yy, xx = np.mgrid[0:P, 0:P]
    spot = lambda r, c, a: a * np.exp(-((yy - r) ** 2 + (xx - c) ** 2) / 2)
    clean = np.stack([1440 + spot(31, 31, 1500) for _ in range(n)])
    target = clean + rng.normal(0, 203, clean.shape)
    dots = sum(spot(r, c, 150) for r, c in rng.integers(8, 56, (10, 2)))
    preds = {"perfect": clean,
             "missed molecule": np.full_like(clean, 1440.0),
             "invented spot": clean + spot(12, 48, 1500),
             "faint background dots": clean + dots}
    loss = loss_wavelet_auto(target)
    as_tensor = lambda a: tf.constant(np.asarray(a, np.float32)[..., None])
    y_true = as_tensor(target)
    for name, p in preds.items():
        print(f"  {name:22s} loss {float(loss(y_true, as_tensor(p))):.3f}   "
              f"MAE {float(tf.reduce_mean(tf.abs(as_tensor(p) - y_true))):7.2f}")