"""
Training losses for musical-vocal reconstruction.

  * multi-resolution STFT loss  (spectral convergence + log-magnitude L1 at 3 resolutions)
  * waveform reconstruction loss (L1, time-aligned)
  * compressed complex spectral loss (phase-aware)
  * pitch-preservation loss: normalised autocorrelation (periodicity function over the 60-1000 Hz
    lag range) of output vs. clean, weighted by the clean signal's voicing - penalises pitch shifts,
    octave errors, lost vibrato and loss of harmonicity, and is fully differentiable
  * voice-identity loss: either low-quefrency cepstral (spectral envelope / formant) distance, or
    cosine distance of a frozen ECAPA-TDNN speaker embedding (SpeechBrain, optional)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiResSTFTLoss(nn.Module):
    def __init__(self, resolutions=((512, 128), (1024, 256), (2048, 512))):
        super().__init__()
        self.res = resolutions

    def forward(self, y, t):
        loss = 0.0
        for n, h in self.res:
            win = torch.hann_window(n, device=y.device)
            Y = torch.stft(y, n, h, window=win, return_complex=True).abs()
            T = torch.stft(t, n, h, window=win, return_complex=True).abs()
            sc = torch.norm(T - Y, p="fro") / (torch.norm(T, p="fro") + 1e-7)
            mag = F.l1_loss(torch.log(Y + 1e-5), torch.log(T + 1e-5))
            loss = loss + sc + mag
        return loss / len(self.res)


def compressed_spec_loss(spec_y, spec_t, c=0.3):
    def comp(s):
        mag = torch.sqrt(s[:, 0] ** 2 + s[:, 1] ** 2 + 1e-12)
        return s * (mag ** (c - 1)).unsqueeze(1), mag ** c
    ys, ym = comp(spec_y); ts, tm = comp(spec_t)
    return F.mse_loss(ys, ts) + F.mse_loss(ym, tm)


class PitchPreservationLoss(nn.Module):
    """L1 between normalised autocorrelation functions of output and clean on voiced frames (16 kHz)."""

    def __init__(self, sr=48000, frame=1024, hop=256, fmin=60.0, fmax=1000.0):
        super().__init__()
        self.decim = sr // 16000
        self.frame, self.hop = frame, hop
        self.lmin, self.lmax = int(16000 / fmax), int(16000 / fmin)

    def nacf(self, x):
        x = F.avg_pool1d(x.unsqueeze(1), self.decim, self.decim).squeeze(1)       # crude anti-alias + decimate
        fr = x.unfold(-1, self.frame, self.hop)                                    # [B, T, frame]
        fr = fr - fr.mean(-1, keepdim=True)
        n = 2 * self.frame
        X = torch.fft.rfft(fr, n)
        ac = torch.fft.irfft(X * X.conj(), n)[..., : self.lmax + 1]
        ac = ac / (ac[..., :1] + 1e-6)
        return ac[..., self.lmin:], fr.pow(2).mean(-1)

    def forward(self, y, t):
        ay, _ = self.nacf(y)
        at, et = self.nacf(t)
        voicing = (at.max(-1).values > 0.6).float() * (et > et.mean(-1, keepdim=True) * 0.05).float()
        w = voicing / (voicing.sum() + 1e-6)
        return ((ay - at).abs().mean(-1) * w).sum()


class CepstralIdentityLoss(nn.Module):
    """Spectral-envelope (formant / timbre) preservation: L1 on low-quefrency cepstra of log-mel spectra."""

    def __init__(self, sr=48000, n_fft=1024, hop=256, n_mels=80, n_ceps=30):
        super().__init__()
        import torchaudio
        self.mel = torchaudio.transforms.MelSpectrogram(sr, n_fft=n_fft, hop_length=hop, n_mels=n_mels, f_min=50, f_max=16000, power=2.0)
        dct = torch.zeros(n_mels, n_ceps)
        for k in range(n_ceps):
            dct[:, k] = torch.cos(torch.pi / n_mels * (torch.arange(n_mels) + 0.5) * (k + 1))
        self.register_buffer("dct", dct)

    def forward(self, y, t):
        ly = torch.log(self.mel(y) + 1e-6).transpose(1, 2)   # [B, T, M]
        lt = torch.log(self.mel(t) + 1e-6).transpose(1, 2)
        active = (lt.mean(-1) > lt.mean(-1).amax(-1, keepdim=True) - 8).float()
        d = (ly @ self.dct - lt @ self.dct).abs().mean(-1)
        return (d * active).sum() / (active.sum() + 1e-6)


class EcapaIdentityLoss(nn.Module):
    """1 - cos(ECAPA(y), ECAPA(clean)); frozen SpeechBrain encoder at 16 kHz."""

    def __init__(self, device):
        super().__init__()
        from speechbrain.inference.speaker import EncoderClassifier
        self.enc = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": str(device)})
        for p in self.enc.mods.parameters():
            p.requires_grad_(False)

    def forward(self, y, t):
        import torchaudio.functional as AF
        y16, t16 = AF.resample(y, 48000, 16000), AF.resample(t, 48000, 16000)
        ey = self.enc.encode_batch(y16).squeeze(1)
        with torch.no_grad():
            et = self.enc.encode_batch(t16).squeeze(1)
        return (1 - F.cosine_similarity(ey, et, dim=-1)).mean()


class RevoiceLoss(nn.Module):
    def __init__(self, cfg, device):
        super().__init__()
        self.w = cfg
        self.mrstft = MultiResSTFTLoss()
        self.pitch = PitchPreservationLoss()
        self.ident = EcapaIdentityLoss(device) if cfg.get("identity_model", "cepstral") == "ecapa" else CepstralIdentityLoss()

    def forward(self, y, t, spec_y, spec_t):
        parts = {
            "mrstft": self.mrstft(y, t),
            "wave": F.l1_loss(y, t),
            "cspec": compressed_spec_loss(spec_y, spec_t),
            "pitch": self.pitch(y, t),
            "identity": self.ident(y, t),
        }
        total = sum(self.w.get(f"w_{k}", 1.0) * v for k, v in parts.items())
        return total, {k: float(v.detach()) for k, v in parts.items()}
