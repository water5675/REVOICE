"""
RevoiceNet - causal band-split recurrent network for musical-vocal reconstruction.

Operates on the STFT (n_fft=1024, hop=256, sqrt-Hann, 48 kHz) exactly as the plugin computes it.
Per frame and band it predicts a bounded complex ratio mask M (keeps the singer's own harmonics,
phase and timing) plus a small gated complex residual R (to regenerate bandwidth / clipped energy):

        Y_c = M * X_c + g * R          (in the power-law compressed domain, c = 0.3)

Causality: recurrence over time is unidirectional (time-GRU per band); the only bidirectional
modelling is ACROSS FREQUENCY within one frame, so the network streams frame by frame with a
small explicit state  h = [n_blocks, n_bands, dim]  and identical results to offline processing.
"""
import torch
import torch.nn as nn

N_FFT, HOP = 1024, 256
N_BINS = N_FFT // 2 + 1
COMPRESS = 0.3


def band_widths(n_bins=N_BINS):
    """~1/6-1/3 octave bands; finer at low frequencies where vocal harmonics are dense."""
    widths, used = [], 0
    for limit_bin, w in ((22, 2), (86, 4), (171, 8), (342, 16), (n_bins, 32)):   # ~1k, 4k, 8k, 16k, 24k
        while used + w <= limit_bin:
            widths.append(w); used += w
    if used < n_bins:
        widths.append(n_bins - used)
    assert sum(widths) == n_bins
    return widths


class RevoiceNet(nn.Module):
    def __init__(self, dim=96, n_blocks=2):
        super().__init__()
        self.widths = band_widths()
        self.n_bands = len(self.widths)
        self.dim, self.n_blocks = dim, n_blocks
        self.enc = nn.ModuleList([nn.Sequential(nn.Linear(3 * w, dim), nn.LayerNorm(dim)) for w in self.widths])
        self.time_rnn = nn.ModuleList([nn.GRU(dim, dim, batch_first=True) for _ in range(n_blocks)])
        self.time_norm = nn.ModuleList([nn.LayerNorm(dim) for _ in range(n_blocks)])
        self.band_rnn = nn.ModuleList([nn.GRU(dim, dim // 2, batch_first=True, bidirectional=True) for _ in range(n_blocks)])
        self.band_norm = nn.ModuleList([nn.LayerNorm(dim) for _ in range(n_blocks)])
        self.dec = nn.ModuleList([nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, 5 * w)) for w in self.widths])

    def initial_state(self, batch=1, device="cpu"):
        return torch.zeros(self.n_blocks, batch * self.n_bands, self.dim, device=device)

    def forward(self, spec, h):
        """spec: [B, 2, T, F] linear STFT (real, imag);  h: [n_blocks, B*K, D].  Returns (spec_out, h_out)."""
        B, _, T, F = spec.shape
        re, im = spec[:, 0], spec[:, 1]                                   # [B, T, F]
        mag = torch.sqrt(re * re + im * im + 1e-12)
        scale = mag ** (COMPRESS - 1.0)
        xr, xi = re * scale, im * scale                                   # compressed complex
        feats = torch.stack([xr, xi, mag ** COMPRESS], dim=-1)            # [B, T, F, 3]

        bands, start = [], 0
        for k, w in enumerate(self.widths):
            bands.append(self.enc[k](feats[:, :, start:start + w, :].reshape(B, T, 3 * w)))
            start += w
        z = torch.stack(bands, dim=2)                                     # [B, T, K, D]
        K, D = self.n_bands, self.dim

        h_out = []
        for b in range(self.n_blocks):
            # causal recurrence over time, per band
            zt = z.permute(0, 2, 1, 3).reshape(B * K, T, D)
            yt, hb = self.time_rnn[b](zt, h[b:b + 1])
            h_out.append(hb)
            z = self.time_norm[b](z + yt.reshape(B, K, T, D).permute(0, 2, 1, 3))
            # within-frame modelling across bands (no time context -> stays causal)
            zb = z.reshape(B * T, K, D)
            yb, _ = self.band_rnn[b](zb)
            z = self.band_norm[b](z + yb.reshape(B, T, K, D))

        out_r, out_i, start = [], [], 0
        for k, w in enumerate(self.widths):
            o = self.dec[k](z[:, :, k, :]).reshape(B, T, w, 5)
            mr, mi = 1.5 * torch.tanh(o[..., 0]), 1.5 * torch.tanh(o[..., 1])
            gate = torch.sigmoid(o[..., 4] - 2.0)                          # residual is off unless needed
            rr, ri = o[..., 2] * gate, o[..., 3] * gate
            br, bi = xr[:, :, start:start + w], xi[:, :, start:start + w]
            out_r.append(mr * br - mi * bi + rr)
            out_i.append(mr * bi + mi * br + ri)
            start += w
        yr, yi = torch.cat(out_r, dim=-1), torch.cat(out_i, dim=-1)       # compressed domain
        ymag = torch.sqrt(yr * yr + yi * yi + 1e-12)
        dec = ymag ** (1.0 / COMPRESS - 1.0)                              # decompress
        spec_out = torch.stack([yr * dec, yi * dec], dim=1)
        return spec_out, torch.cat(h_out, dim=0)


def stft(x):
    """x: [B, N] -> [B, 2, T, F]: same window, size, hop and (unnormalised) scaling as the plugin.
    Training uses centred framing so the ISTFT is well defined at the edges; the network is
    frame-local + causal, so the absolute frame offset is irrelevant at inference."""
    win = torch.hann_window(N_FFT, periodic=True, device=x.device).sqrt()
    S = torch.stft(x, N_FFT, HOP, window=win, center=True, pad_mode="constant", return_complex=True)   # [B, F, T]
    return torch.stack([S.real, S.imag], dim=1).transpose(2, 3)


def istft(spec, length):
    win = torch.hann_window(N_FFT, periodic=True, device=spec.device).sqrt()
    S = torch.complex(spec[:, 0], spec[:, 1]).transpose(1, 2)
    return torch.istft(S, N_FFT, HOP, window=win, center=True, length=length)
