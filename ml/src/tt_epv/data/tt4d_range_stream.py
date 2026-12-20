"""
HTTP-Range ZIP64 selective streamer for TT4D (Rahmanian, Kienzle, Gossard et al., ACM MM 2026).

Why this exists:
  The full TT4D archive is 56.83 GB (223,318 clips), which is too large and slow to bulk-download
  for reproducible benchmarks. By reading the 31.04 MB ZIP64 Central Directory once via HTTP 206
  Range requests, we can selectively stream individual singles matches in milliseconds.
"""

from __future__ import annotations

import http.client
import io
import pickle
import re
import struct
import threading
import urllib.request
import zlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TT4D_HOST = "people.eecs.berkeley.edu"
TT4D_PATH = "/~nimsi/tt4d/tt4d_pickles.zip"
TT4D_ZIP_URL = f"https://{TT4D_HOST}{TT4D_PATH}"
TT4D_CD_OFFSET = 56797808119
TT4D_CD_SIZE = 32551399

_TLS_LOCAL = threading.local()

CLIP_REGEX = re.compile(
    r"([A-Za-z0-9_-]{11})_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_tt4d_processed\.pkl$"
)


class _StubObj:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass


class _TT4DStubUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if module.startswith(("ttg", "rtt_utils", "game_dynamics")):
            return type(f"{module}.{name}", (_StubObj,), {})
        return super().find_class(module, name)


@dataclass(frozen=True)
class TT4DIndexEntry:
    video_id: str
    start_frame: int
    end_frame: int
    sets_a: int
    pts_a: int
    sets_b: int
    pts_b: int
    local_header_offset: int
    compressed_size: int
    uncompressed_size: int
    compression_method: int
    filename: str


def load_tt4d_index(raw_dir: Path) -> dict[str, list[TT4DIndexEntry]]:
    """Loads & parses the 31 MB ZIP64 Central Directory into per-match sorted clip lists."""
    cd_path = raw_dir / "tt4d_central_dir.bin"
    cd_path.parent.mkdir(parents=True, exist_ok=True)
    if not cd_path.exists():
        req = urllib.request.Request(
            TT4D_ZIP_URL,
            headers={
                "Range": f"bytes={TT4D_CD_OFFSET}-{TT4D_CD_OFFSET + TT4D_CD_SIZE - 1}",
                "User-Agent": "tt-epv-research",
            },
        )
        cd_path.write_bytes(urllib.request.urlopen(req, timeout=60).read())

    buf = cd_path.read_bytes()
    pos = 0
    by_video: dict[str, list[TT4DIndexEntry]] = defaultdict(list)

    while pos + 46 <= len(buf) and buf[pos : pos + 4] == b"PK\x01\x02":
        comp_method = struct.unpack_from("<H", buf, pos + 10)[0]
        comp_size, uncomp_size = struct.unpack_from("<II", buf, pos + 20)
        fname_len, extra_len, comment_len = struct.unpack_from("<HHH", buf, pos + 28)
        local_hdr_off = struct.unpack_from("<I", buf, pos + 42)[0]
        fname = buf[pos + 46 : pos + 46 + fname_len].decode("utf-8", errors="replace")
        extra = buf[pos + 46 + fname_len : pos + 46 + fname_len + extra_len]

        ep = 0
        while ep + 4 <= len(extra):
            eid, esz = struct.unpack_from("<HH", extra, ep)
            edata = extra[ep + 4 : ep + 4 + esz]
            if eid == 0x0001:
                qpos = 0
                if uncomp_size == 0xFFFFFFFF:
                    uncomp_size = struct.unpack_from("<Q", edata, qpos)[0]
                    qpos += 8
                if comp_size == 0xFFFFFFFF:
                    comp_size = struct.unpack_from("<Q", edata, qpos)[0]
                    qpos += 8
                if local_hdr_off == 0xFFFFFFFF:
                    local_hdr_off = struct.unpack_from("<Q", edata, qpos)[0]
                    qpos += 8
            ep += 4 + esz

        pos += 46 + fname_len + extra_len + comment_len
        base = fname.split("/")[-1]
        m = CLIP_REGEX.match(base)
        if m:
            vid, f0, f1, sA, pA, sB, pB = m.groups()
            by_video[vid].append(
                TT4DIndexEntry(
                    video_id=vid,
                    start_frame=int(f0),
                    end_frame=int(f1),
                    sets_a=int(sA),
                    pts_a=int(pA),
                    sets_b=int(sB),
                    pts_b=int(pB),
                    local_header_offset=local_hdr_off,
                    compressed_size=comp_size,
                    uncompressed_size=uncomp_size,
                    compression_method=comp_method,
                    filename=base,
                )
            )

    for vid in by_video:
        by_video[vid].sort(key=lambda e: e.start_frame)
    return dict(by_video)


def _range_get_keepalive(start_byte: int, end_byte: int) -> bytes:
    """Fetches an exact byte range with strict socket timeout so stalled connections never hang."""
    req = urllib.request.Request(
        TT4D_ZIP_URL,
        headers={
            "Range": f"bytes={start_byte}-{end_byte}",
            "User-Agent": "tt-epv-research",
        },
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return resp.read()


def fetch_tt4d_clip_dict(entry: TT4DIndexEntry, cache_dir: Path | None = None) -> dict[str, Any]:
    """Fetches and unpickles a single TT4D clip via HTTP 206 Range (with optional local disk cache)."""
    if cache_dir is not None:
        cfile = cache_dir / entry.video_id / entry.filename
        if cfile.exists():
            return _TT4DStubUnpickler(io.BytesIO(cfile.read_bytes())).load().__dict__

    end_byte = entry.local_header_offset + 30 + 256 + entry.compressed_size
    chunk = _range_get_keepalive(entry.local_header_offset, end_byte)
    fn_len, ex_len = struct.unpack_from("<HH", chunk, 26)
    start_data = 30 + fn_len + ex_len
    comp_bytes = chunk[start_data : start_data + entry.compressed_size]
    raw_bytes = zlib.decompress(comp_bytes, -15) if entry.compression_method == 8 else comp_bytes

    if cache_dir is not None:
        cfile = cache_dir / entry.video_id / entry.filename
        cfile.parent.mkdir(parents=True, exist_ok=True)
        cfile.write_bytes(raw_bytes)

    return _TT4DStubUnpickler(io.BytesIO(raw_bytes)).load().__dict__


if __name__ == "__main__":
    raw_dir = Path(__file__).resolve().parents[4] / "data" / "raw_samples"
    idx = load_tt4d_index(raw_dir)
    top_vids = sorted(idx.items(), key=lambda kv: len(kv[1]), reverse=True)[:10]
    for vid, clips in top_vids:
        d0 = fetch_tt4d_clip_dict(clips[0], cache_dir=raw_dir / "tt4d_cache")
        lbl = d0.get("label")
        print(f"Match {vid}: clips={len(clips)}, type={lbl}")
        if lbl == "singles":
            for c in clips[:15]:
                d = fetch_tt4d_clip_dict(c, cache_dir=raw_dir / "tt4d_cache")
                b3 = d["ball_3d"]
                h = d["hit_indices"]
                first_side = "L" if b3[h[0], 0] < 0 else "R"
                last_side = "L" if b3[h[-1], 0] < 0 else "R"
                parity = ((c.pts_a + c.pts_b) // 2) % 2
                print(
                    f"  score=({c.sets_a}:{c.pts_a:2d} - {c.sets_b}:{c.pts_b:2d}) "
                    f"tot={c.pts_a + c.pts_b:2d} par={parity} | hits={len(h):2d} "
                    f"first={first_side} last={last_side} | x0={b3[h[0], 0]:+.2f} x_end={b3[h[-1], 0]:+.2f}"
                )
            break
