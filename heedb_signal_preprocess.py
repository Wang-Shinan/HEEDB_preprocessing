"""
HEEDB 信号预处理骨架 (CLEF 风格)
================================

EDF (逐站点 fs) -> 19 通道 10-20 -> resample 200 Hz -> 带通+陷波
  -> 切 1280 s 非重叠段 -> 逐通道 multitaper 频谱图 -> dB -> 归一化 [-1,1]
  -> 输出 spec[19,128,2048] + chan_mask[19] + time_mask[2048]

依据: HEEDB_preprocessing_spec.md (v1.0)。参数严格对齐 CLEF Appendix C。

依赖: numpy, scipy, mne (读 EDF / resample)。multitaper 用 scipy.signal.windows.dpss。
该文件是**骨架**: 信号 pipeline 可直接跑; 标签/链接部分留 TODO 桩。

用法:
    from heedb_signal_preprocess import CFG, process_edf
    for sample in process_edf("/path/to/file.edf", native_fs=256):
        ...  # sample["spec"], sample["chan_mask"], sample["time_mask"]

smoke test (无需真实 EDF):
    python heedb_signal_preprocess.py --selftest
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Iterator
import numpy as np
from scipy.signal import butter, sosfiltfilt, iirnotch, filtfilt, resample_poly
from scipy.signal.windows import dpss


# ----------------------------------------------------------------------------
# 配置 (对齐 spec §1)
# ----------------------------------------------------------------------------
@dataclass
class Config:
    target_fs: int = 200                 # 重采样目标
    montage_19: tuple = (               # 标准 10-20, 固定顺序 (spec §1.3)
        "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
        "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz",
    )
    # 滤波 (spec §1.4)
    bandpass: tuple = (0.1, 75.0)
    line_freq: float = 60.0              # 美国院区; 陷波至 Nyquist 的谐波
    notch_q: float = 30.0
    # multitaper (spec §1.5)
    win_sec: float = 4.0                 # 800 samples @200Hz
    hop_sec: float = 0.625               # 125 samples
    nw: float = 2.0                      # time-halfbandwidth product
    n_tapers: int = 3                    # K, 低偏 eigenvalue>0.9
    fmax: float = 32.0                   # [0,32) Hz
    freq_res: float = 0.25               # -> H=128 bins
    # 段 (spec §1.7)
    seg_sec: int = 1280                  # -> W=2048 帧
    # 归一化 (spec §1.6)
    db_clip: float = 40.0                # [-40,40] dB -> [-1,1]

    # 派生量
    @property
    def win_n(self) -> int:    return int(round(self.win_sec * self.target_fs))   # 800
    @property
    def hop_n(self) -> int:    return int(round(self.hop_sec * self.target_fs))   # 125
    @property
    def nfft(self) -> int:     return int(round(self.target_fs / self.freq_res))  # 800
    @property
    def n_freq(self) -> int:   return int(round(self.fmax / self.freq_res))       # 128
    @property
    def seg_n(self) -> int:    return self.seg_sec * self.target_fs               # 256000
    @property
    def n_frames(self) -> int: return self.seg_n // self.hop_n                    # 2048

CFG = Config()


# ----------------------------------------------------------------------------
# 站点原生采样率 (spec §1.2). None = 运行时从 EDF header 探测
# ----------------------------------------------------------------------------
SITE_FS = {"S0001": 256, "I0002": 256, "I0003": 200, "I0009": 256}

def native_fs_for_site(site_id: str) -> int | None:
    return SITE_FS.get(site_id)  # 未知站点 -> None, 调用方从 header 读


# ----------------------------------------------------------------------------
# 1. 重采样 (spec §1.2)
# ----------------------------------------------------------------------------
def resample_to_target(x: np.ndarray, native_fs: int, cfg: Config = CFG) -> np.ndarray:
    """x: [C, T] -> [C, T'] @ target_fs. 256->200 用比值 25/32 polyphase."""
    if native_fs == cfg.target_fs:
        return x
    from math import gcd
    g = gcd(cfg.target_fs, native_fs)
    up, down = cfg.target_fs // g, native_fs // g   # 256->200: up=25, down=32
    return resample_poly(x, up, down, axis=-1)


# ----------------------------------------------------------------------------
# 2. 滤波 (spec §1.4): 带通 + 谐波陷波, 零相位
# ----------------------------------------------------------------------------
def filter_signal(x: np.ndarray, cfg: Config = CFG) -> np.ndarray:
    fs = cfg.target_fs
    nyq = fs / 2.0
    lo, hi = cfg.bandpass
    sos = butter(4, [lo / nyq, min(hi, nyq * 0.999) / nyq], btype="band", output="sos")
    y = sosfiltfilt(sos, x, axis=-1)
    # 60 Hz 及谐波陷波至 Nyquist
    f = cfg.line_freq
    while f < nyq:
        b, a = iirnotch(f / nyq, cfg.notch_q)
        y = filtfilt(b, a, y, axis=-1)
        f += cfg.line_freq
    return y


# ----------------------------------------------------------------------------
# 3. multitaper 频谱图 (spec §1.5)
# ----------------------------------------------------------------------------
def _dpss_tapers(cfg: Config = CFG):
    """返回 (tapers[K, win_n], eigvals[K]). 低偏: 仅保留 eigenvalue>0.9。"""
    tapers, eigs = dpss(cfg.win_n, cfg.nw, cfg.n_tapers, return_ratios=True)
    keep = eigs > 0.9
    if keep.sum() == 0:        # 兜底
        keep[:] = True
    return tapers[keep], eigs[keep]

def multitaper_spectrogram(sig: np.ndarray, cfg: Config = CFG) -> np.ndarray:
    """单通道 sig[T] (已 resample/滤波) -> dB 频谱图 [n_freq=128, n_frames=2048].
    中心化 padding 使帧数 = seg_n // hop_n。"""
    tapers, eigs = _dpss_tapers(cfg)
    win_n, hop_n, nfft = cfg.win_n, cfg.hop_n, cfg.nfft
    n_frames = cfg.n_frames
    pad = win_n // 2
    xp = np.pad(sig, (pad, pad), mode="reflect")
    out = np.empty((cfg.n_freq, n_frames), dtype=np.float32)
    w_sum = eigs.sum()
    for i in range(n_frames):
        start = i * hop_n
        seg = xp[start:start + win_n]
        if seg.shape[0] < win_n:                       # 尾部补零
            seg = np.pad(seg, (0, win_n - seg.shape[0]))
        # 各 taper 的 |FFT|^2, 特征值加权平均
        psd = np.zeros(nfft // 2 + 1, dtype=np.float64)
        for tap, ev in zip(tapers, eigs):
            fft = np.fft.rfft(seg * tap, n=nfft)
            psd += ev * (np.abs(fft) ** 2)
        psd = psd / (w_sum * cfg.target_fs)            # 按 taper 权重 + fs 归一
        out[:, i] = 10.0 * np.log10(psd[:cfg.n_freq] + 1e-12)
    return out  # dB


def normalize_db(spec_db: np.ndarray, cfg: Config = CFG) -> np.ndarray:
    """[-40,40] dB -> [-1,1], 硬截断 (spec §1.6)."""
    return np.clip(spec_db / cfg.db_clip, -1.0, 1.0).astype(np.float32)


# ----------------------------------------------------------------------------
# 4. 通道选择 (spec §1.3)
# ----------------------------------------------------------------------------
def select_19ch(data: np.ndarray, ch_names: list[str], cfg: Config = CFG):
    """data[C_all, T], ch_names -> (data19[19,T], chan_mask[19]).
    缺失通道置零, mask=0。命名大小写不敏感。"""
    lut = {c.lower(): i for i, c in enumerate(ch_names)}
    T = data.shape[-1]
    out = np.zeros((19, T), dtype=data.dtype)
    mask = np.zeros(19, dtype=np.uint8)
    for k, name in enumerate(cfg.montage_19):
        j = lut.get(name.lower())
        if j is not None:
            out[k] = data[j]
            mask[k] = 1
    return out, mask


# ----------------------------------------------------------------------------
# 5. 切段 (spec §1.7): 非重叠 1280 s, 不足补零 + time_mask
# ----------------------------------------------------------------------------
def segment(data19: np.ndarray, native_fs: int, cfg: Config = CFG) -> Iterator[tuple[np.ndarray, int]]:
    """data19[19, T] @native_fs -> 逐段 (seg[19, seg_native], valid_native_samples).
    按**时间(秒)**切, 段长 = seg_sec * native_fs; 非重叠。尾段补零 (O2)。"""
    seg_native = cfg.seg_sec * native_fs         # 1280 s @ native fs
    T = data19.shape[-1]
    n_full = T // seg_native
    for s in range(n_full):
        yield data19[:, s * seg_native:(s + 1) * seg_native], seg_native
    rem = T - n_full * seg_native
    if rem > 0:
        seg = np.zeros((19, seg_native), dtype=data19.dtype)
        seg[:, :rem] = data19[:, n_full * seg_native:]
        yield seg, rem


def frame_time_mask(valid_samples: int, cfg: Config = CFG) -> np.ndarray:
    """valid_samples -> time_mask[2048] (1=有效帧)。"""
    valid_frames = min(cfg.n_frames, valid_samples // cfg.hop_n)
    m = np.zeros(cfg.n_frames, dtype=np.uint8)
    m[:valid_frames] = 1
    return m


# ----------------------------------------------------------------------------
# 6. 端到端: 一个 EDF -> 多个段样本
# ----------------------------------------------------------------------------
def load_edf(path: str):
    """读 EDF -> (data[C,T], ch_names, native_fs)。需要 mne。"""
    import mne
    raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
    return raw.get_data(), list(raw.ch_names), int(round(raw.info["sfreq"]))


def process_array(data: np.ndarray, ch_names: list[str], native_fs: int,
                  cfg: Config = CFG) -> Iterator[dict]:
    """已加载的 [C_all, T] 信号 -> 逐段 dict. 不依赖 mne, smoke/test 友好。"""
    data19, chan_mask = select_19ch(data, ch_names, cfg)
    for seg_idx, (seg, valid) in enumerate(segment(data19, native_fs, cfg)):
        seg = resample_to_target(seg, native_fs, cfg)     # 段内 resample -> 长度 = seg_n
        seg = filter_signal(seg, cfg)
        valid_rs = int(round(valid * cfg.target_fs / native_fs))
        spec = np.stack([
            normalize_db(multitaper_spectrogram(seg[c], cfg), cfg) for c in range(19)
        ], axis=0)                                  # [19,128,2048]
        spec *= chan_mask[:, None, None]            # 缺失通道置零
        yield {
            "spec": spec.astype(np.float16),
            "chan_mask": chan_mask,
            "time_mask": frame_time_mask(valid_rs, cfg),
            "seg_idx": seg_idx,
        }


def process_edf(path: str, native_fs: int | None = None, cfg: Config = CFG) -> Iterator[dict]:
    """EDF -> 逐段 dict{spec[19,128,2048], chan_mask[19], time_mask[2048], seg_idx}."""
    data, ch_names, hdr_fs = load_edf(path)
    fs = native_fs or hdr_fs                       # 优先显式传入, 否则用 header
    yield from process_array(data, ch_names, fs, cfg)


# ----------------------------------------------------------------------------
# 标签 / 链接 — 桩 (spec §2-3, 留待数据源确认)
# ----------------------------------------------------------------------------
def load_i0002_findings(csv_path: str):
    """TODO: 读 I0002_EEG_reports_findings.csv -> {(patient,session): {label: 1/0/None}}.
    空值=未提及 (None), 不可当 0。每标签独立 valid mask。"""
    raise NotImplementedError("spec §2.1")

def build_disease_labels(*a, **k):  raise NotImplementedError("spec §2.2 (需 Phecode 映射 O5)")
def build_med_labels(*a, **k):      raise NotImplementedError("spec §2.3 (需 PRN 列 O4)")
def patient_split(*a, **k):         raise NotImplementedError("spec §3 (80/10/10, 患者级)")


# ----------------------------------------------------------------------------
# self-test: 验证频率网格 + pipeline 形状 (无需真实 EDF)
# ----------------------------------------------------------------------------
def _selftest():
    c = CFG
    assert c.win_n == 800,    f"win_n={c.win_n}"
    assert c.hop_n == 125,    f"hop_n={c.hop_n}"
    assert c.nfft == 800,     f"nfft={c.nfft}"
    assert c.n_freq == 128,   f"n_freq={c.n_freq}"
    assert c.seg_n == 256000, f"seg_n={c.seg_n}"
    assert c.n_frames == 2048, f"n_frames={c.n_frames}"
    print(f"[grid] win={c.win_n} hop={c.hop_n} nfft={c.nfft} "
          f"H={c.n_freq} W={c.n_frames}  OK")

    # 合成 256Hz 信号, 走完整段 pipeline
    rng = np.random.default_rng(0)
    native = 256
    T = c.seg_sec * native                                   # 一整段
    raw = rng.standard_normal((25, T)).astype(np.float32) * 20  # 25 杂通道
    # 10 Hz 正弦注入到 C3, 验证频谱峰位
    t = np.arange(T) / native
    names = ["EOG", "ECG"] + list(c.montage_19) + ["X1", "X2", "FLOW", "ABD"]
    c3_idx = names.index("C3")
    raw[c3_idx] += 50 * np.sin(2 * np.pi * 10 * t)

    data19, cmask = select_19ch(raw, names)
    assert cmask.sum() == 19, f"chan_mask sum={cmask.sum()}"
    seg = next(iter(segment(data19, native)))[0]
    assert seg.shape[-1] == c.seg_sec * native, seg.shape   # 段长 @native fs
    seg = resample_to_target(seg, native)
    assert seg.shape[-1] == c.seg_n, seg.shape              # resample -> 256000
    seg = filter_signal(seg)
    spec = normalize_db(multitaper_spectrogram(seg[c.montage_19.index("C3")]))
    assert spec.shape == (128, 2048), spec.shape
    assert spec.min() >= -1.0 and spec.max() <= 1.0, (spec.min(), spec.max())
    peak_bin = spec.mean(axis=1).argmax()
    peak_hz = peak_bin * c.freq_res
    print(f"[pipeline] spec shape={spec.shape} range=[{spec.min():.3f},{spec.max():.3f}]")
    print(f"[pipeline] C3 谱峰 @ {peak_hz:.2f} Hz (注入 10 Hz)  "
          f"{'OK' if abs(peak_hz-10) <= 0.5 else 'CHECK'}")

    print("[selftest] all shape/grid checks passed.")

if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        _selftest()
    else:
        print(__doc__)
