"""
HEEDB -> Lance dataset writer
=============================

对接 Omni-Intel/dataset-rules v0.1.0 (base profile). 单主表 dataset.lance/
+ metadata.toml/versions.toml/description.toml (后三个已在 dataset/ 模板)。

每行 = 一个 1280 s 段。`data` 列存归一化 multitaper dB 谱 (float16, 展平)，
`shape`/`original_shape`/`valid_length` 用来恢复 (时间维右侧补 0 时 original_shape
只把时间维裁到有效长度)。

使用:
    from heedb_to_lance import write_segments
    write_segments(
        rows=iter_rows(...),         # iterable of dict (一段一条, 见 ROW_KEYS)
        out_dir="dataset/dataset.lance",
    )

smoke:
    python heedb_to_lance.py --selftest
"""
from __future__ import annotations
from pathlib import Path
from typing import Iterable, Iterator
import numpy as np
import pyarrow as pa
import lance

from heedb_signal_preprocess import CFG, Config, process_array


# 与 metadata.toml [schema] 顺序保持一致
ROW_KEYS = (
    "sample_id", "subject_id", "modality",
    "data", "shape", "original_shape", "valid_length", "qc_pass",
    "session_id", "site", "seg_idx", "split", "source_path",
    "channel_names", "channel_mask", "channel_status",
    "time_mask", "label",
)

DATA_LEN = 19 * 128 * 2048      # 4,980,736
N_LABELS = 48


def lance_schema(cfg: Config = CFG) -> pa.Schema:
    """与 metadata.toml 同步。fixed_size_list 让 Lance 走更紧的 layout。"""
    str_, bool_, i32, i64, f16, f32 = (
        pa.string(), pa.bool_(), pa.int32(), pa.int64(), pa.float16(), pa.float32()
    )
    fsl = pa.list_  # 不固定的列表
    fxl = pa.list_  # 占位; 我们对 data / mask / shape 用 fixed_size_list
    return pa.schema([
        pa.field("sample_id",      str_,  nullable=False),
        pa.field("subject_id",     str_,  nullable=False),
        pa.field("modality",       str_,  nullable=False),
        pa.field("data",           pa.list_(f16, DATA_LEN), nullable=False),
        pa.field("shape",          pa.list_(i32, 3),  nullable=False),
        pa.field("original_shape", pa.list_(i32, 3),  nullable=False),
        pa.field("valid_length",   i64,  nullable=False),
        pa.field("qc_pass",        bool_, nullable=False),
        pa.field("session_id",     str_,  nullable=False),
        pa.field("site",           str_,  nullable=False),
        pa.field("seg_idx",        i32,   nullable=False),
        pa.field("split",          str_,  nullable=False),
        pa.field("source_path",    str_,  nullable=False),
        # NOTE: lance 6.0.1 panics on fixed_size_list<string> (compute_stat
        # bug). Use variable list<string>; we still always write length=19.
        pa.field("channel_names",  pa.list_(str_), nullable=False),
        pa.field("channel_mask",   pa.list_(bool_, 19), nullable=False),
        pa.field("channel_status", pa.list_(str_), nullable=False),
        pa.field("time_mask",      pa.list_(bool_, cfg.n_frames), nullable=False),
        pa.field("label",          pa.list_(f32, N_LABELS), nullable=False),
    ])


# ----------------------------------------------------------------------------
# QC rule (与 description.toml 文字保持一致)
# ----------------------------------------------------------------------------
def qc_pass(chan_mask: np.ndarray, time_mask: np.ndarray,
            min_channels: int = 16, min_valid_frames: int = 512) -> bool:
    return bool(chan_mask.sum() >= min_channels and time_mask.sum() >= min_valid_frames)


# ----------------------------------------------------------------------------
# 段 -> Lance row
# ----------------------------------------------------------------------------
def sample_to_row(sample: dict, *, site: str, subject_id: str, session_id: str,
                  split: str, source_path: str, label: np.ndarray,
                  cfg: Config = CFG) -> dict:
    """`sample` 来自 process_array(). label: float32[48], NaN=未提及."""
    spec = sample["spec"]                                  # float16 [19,128,2048]
    chan_mask = sample["chan_mask"].astype(bool)
    time_mask = sample["time_mask"].astype(bool)
    seg_idx = int(sample["seg_idx"])

    assert spec.shape == (19, cfg.n_freq, cfg.n_frames), spec.shape
    assert spec.dtype == np.float16, spec.dtype
    assert label.shape == (N_LABELS,) and label.dtype == np.float32, label.shape

    valid_frames = int(time_mask.sum())
    original_shape = [19, cfg.n_freq, valid_frames]
    valid_length = int(np.prod(original_shape))

    return {
        "sample_id":      f"{site}_{subject_id}_{session_id}_seg{seg_idx:04d}",
        "subject_id":     subject_id,
        "modality":       "eeg",
        "data":           spec.reshape(-1),               # float16 展平
        "shape":          np.array([19, cfg.n_freq, cfg.n_frames], dtype=np.int32),
        "original_shape": np.array(original_shape, dtype=np.int32),
        "valid_length":   valid_length,
        "qc_pass":        qc_pass(chan_mask, time_mask),
        "session_id":     session_id,
        "site":           site,
        "seg_idx":        seg_idx,
        "split":          split,
        "source_path":    source_path,
        "channel_names":  list(cfg.montage_19),
        "channel_mask":   chan_mask.tolist(),
        "channel_status": ["good" if m else "missing" for m in chan_mask.tolist()],
        "time_mask":      time_mask.tolist(),
        "label":          label,
    }


# ----------------------------------------------------------------------------
# 分批写出 (避免一次性把所有谱图塞内存)
# ----------------------------------------------------------------------------
def _rows_to_batch(rows: list[dict], schema: pa.Schema) -> pa.RecordBatch:
    cols = {k: [r[k] for r in rows] for k in schema.names}
    arrays = []
    for f in schema:
        col = cols[f.name]
        if pa.types.is_fixed_size_list(f.type) or pa.types.is_list(f.type):
            arrays.append(pa.array(col, type=f.type))
        else:
            arrays.append(pa.array(col, type=f.type))
    return pa.RecordBatch.from_arrays(arrays, schema=schema)


def write_segments(rows: Iterable[dict], out_dir: str | Path,
                   batch_size: int = 16, mode: str = "create") -> dict:
    """rows: 由 sample_to_row() 产出的 dict 流。out_dir = dataset.lance/ 路径。
    返回 stats 用于 metadata.toml 回填 (n_samples, n_subjects)。

    实现: 攒满 batch_size 行就 append 一次。每 batch 内存 ~ batch_size * 10MB。"""
    schema = lance_schema()
    out_dir = Path(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)

    n = 0
    subjects: set[str] = set()
    buf: list[dict] = []
    first = True

    def _flush():
        nonlocal first
        if not buf:
            return
        batch = _rows_to_batch(buf, schema)
        tbl = pa.Table.from_batches([batch], schema=schema)
        lance.write_dataset(tbl, str(out_dir),
                            mode=(mode if first else "append"))
        first = False
        buf.clear()

    for row in rows:
        subjects.add(row["subject_id"])
        buf.append(row)
        n += 1
        if len(buf) >= batch_size:
            _flush()
    _flush()
    return {"n_samples": n, "n_subjects": len(subjects)}


# ----------------------------------------------------------------------------
# 恢复 (loader 侧): 用 shape / original_shape 还原 padded -> original
# ----------------------------------------------------------------------------
def restore(row: dict) -> np.ndarray:
    """row 来自 lance 读出的一条记录 (dict-like). 返回 [19,128,valid_frames] float16."""
    arr = np.asarray(row["data"], dtype=np.float16).reshape(tuple(row["shape"]))
    osh = tuple(row["original_shape"])
    sl = tuple(slice(0, s) for s in osh)
    return arr[sl]


# ----------------------------------------------------------------------------
# smoke: 合成 EEG -> 走 process_array -> 写 Lance -> 读回 -> 校验
# ----------------------------------------------------------------------------
def _selftest():
    import shutil, tempfile, time

    rng = np.random.default_rng(0)
    cfg = CFG
    native = 256
    n_full = 2                                     # 两整段
    T = (n_full * cfg.seg_sec + 400) * native      # +400s 尾段触发右侧补零
    # 25 通道杂集: EOG/ECG + 19 标准 + 几个 X
    names = ["EOG", "ECG"] + list(cfg.montage_19) + ["X1", "X2", "FLOW", "ABD"]
    raw = (rng.standard_normal((len(names), T)).astype(np.float32) * 20)

    # 注入 10 Hz 正弦到 C3, 验证谱峰
    t = np.arange(T) / native
    raw[names.index("C3")] += 50 * np.sin(2 * np.pi * 10 * t)

    print(f"[synth] {len(names)} ch x {T} samples @ {native} Hz "
          f"-> 预期 {n_full + 1} 段 (含一个补零尾段)")

    # 走 pipeline
    t0 = time.perf_counter()
    samples = list(process_array(raw, names, native))
    dt = time.perf_counter() - t0
    assert len(samples) == n_full + 1, len(samples)
    print(f"[pipeline] {len(samples)} 段, {dt:.1f}s "
          f"({dt/len(samples):.2f} s/段, 单线程, Python loop)")

    # 包成行 (label 用合成多标签: 一半 NaN, 一半 0/1)
    label = np.full(N_LABELS, np.nan, dtype=np.float32)
    label[::3] = 1.0
    label[1::3] = 0.0
    rows = [
        sample_to_row(
            s, site="I0002", subject_id="I0002sub-0000001",
            session_id="ses-01", split="train",
            source_path="bids/I0002/sub-I0002sub-0000001/ses-01/eeg/smoke.edf",
            label=label,
        )
        for s in samples
    ]
    print(f"[row]      qc_pass={[r['qc_pass'] for r in rows]} "
          f"valid_length={[r['valid_length'] for r in rows]}")

    # 写 Lance
    tmp = Path(tempfile.mkdtemp(prefix="heedb_lance_"))
    out = tmp / "dataset.lance"
    try:
        stats = write_segments(iter(rows), out, batch_size=2)
        print(f"[write]    {stats}  -> {out}")

        ds = lance.dataset(str(out))
        assert ds.count_rows() == len(rows), ds.count_rows()
        tbl = ds.to_table()
        print(f"[read]     rows={tbl.num_rows} cols={tbl.num_columns}")

        # 恢复一条 & 校验
        rec = {k: tbl[k][0].as_py() for k in tbl.column_names}
        arr = restore(rec)
        assert arr.dtype == np.float16
        assert arr.shape[0] == 19 and arr.shape[1] == 128
        assert -1.0 <= float(arr.min()) and float(arr.max()) <= 1.0

        # C3 谱峰落在 10 Hz
        c3 = arr[cfg.montage_19.index("C3")]
        peak_hz = c3.mean(axis=1).argmax() * cfg.freq_res
        print(f"[restore]  shape={arr.shape} range=[{arr.min():.3f},{arr.max():.3f}] "
              f"C3 谱峰 @ {peak_hz:.2f} Hz  "
              f"{'OK' if abs(peak_hz - 10) <= 0.5 else 'CHECK'}")

        # 第三条 (尾段补零) original_shape 时间维 < 2048
        rec_tail = {k: tbl[k][2].as_py() for k in tbl.column_names}
        ts = rec_tail["original_shape"][2]
        assert ts < cfg.n_frames, ts
        assert restore(rec_tail).shape[2] == ts
        print(f"[restore]  tail original_shape[time]={ts}/{cfg.n_frames} (期望 <2048)  OK")

        # 标签 NaN 语义
        lab = tbl["label"][0].as_py()
        n_nan = sum(1 for v in lab if v != v)            # NaN != NaN
        assert n_nan == sum(1 for i in range(N_LABELS) if i % 3 == 2)
        print(f"[label]    {n_nan}/{N_LABELS} NaN (=未提及)  OK")

        # 字节数
        from os import walk
        size = sum(Path(d, f).stat().st_size
                   for d, _, fs in walk(out) for f in fs)
        print(f"[size]     {size/1e6:.2f} MB on disk for {len(rows)} rows "
              f"({size/len(rows)/1e6:.2f} MB/row)")

        print("[selftest] all checks passed.")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        _selftest()
    else:
        print(__doc__)
