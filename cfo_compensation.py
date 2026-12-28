"""Blind fourth-power carrier offset estimation in cycles per sample."""
import numpy as np
import torch


def _offset(z):
    # Eightfold zero padding followed by quadratic interpolation of peak magnitude.
    nfft = 1024
    scale = z.abs().amax(-1, keepdim=True).clamp_min(torch.finfo(z.real.dtype).tiny)
    mag = torch.fft.fft((z / scale) ** 4, n=nfft).abs()
    k = mag.argmax(-1, keepdim=True)
    left, peak, right = [mag.gather(-1, (k + d) % nfft) for d in (-1, 0, 1)]
    curvature = 2 * peak - left - right
    delta = 0.5 * (right - left) / curvature.clamp_min(torch.finfo(peak.dtype).eps)
    freq = (k + delta.clamp(-.5, .5)) / nfft
    return ((freq + .5) % 1 - .5).squeeze(-1) / 4


def _complex(x):
    t = torch.as_tensor(x)
    if t.shape[-2:] != (2, 128) or t.is_complex():
        raise ValueError("Expected real (..., 2, 128) I/Q frames")
    if t.dtype != torch.float64:
        t = t.float()
    return torch.complex(t[..., 0, :], t[..., 1, :])


def estimate_cfo(x):
    """Return the signed offset in [-1/8, 1/8). A spectral line is assumed."""
    f = _offset(_complex(x))
    return f if torch.is_tensor(x) else f.numpy()


def compensate_cfo(x):
    """Remove the estimated phase ramp while retaining the initial carrier phase."""
    z = _complex(x)
    n = torch.arange(128, device=z.device, dtype=z.real.dtype)
    angle = -2 * torch.pi * _offset(z)[..., None] * n
    corrected = z * torch.polar(torch.ones_like(angle), angle)
    y = torch.stack((corrected.real, corrected.imag), dim=-2)
    return y if torch.is_tensor(x) else np.asarray(y)
