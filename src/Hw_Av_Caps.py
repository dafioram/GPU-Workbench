#!/usr/bin/env python3
"""
hw_av_caps.py — Cross-platform (Windows & Linux) CLI tool to inspect
hardware video decode (playback) capabilities, max resolutions, and
optional decode throughput benchmarks per GPU.

Zero third-party Python dependencies (standard library + ctypes only).
- Windows: Enumerates every GPU via DXGI (dxgi.dll), queries D3D11 Video
  Decoder profiles and pixel formats via d3d11.dll (ID3D11VideoDevice), and
  probes max supported resolution (up to 8K) via GetVideoDecoderConfigCount.
- Linux: Enumerates every DRM render node (/dev/dri/renderD*) for Intel/AMD
  via VA-API (libva.so.2 / libva-drm.so.2 + vaGetConfigAttributes for max
  width/height, with vainfo fallback), queries NVIDIA GPUs natively via
  NVDEC (libcuda.so.1 + libnvcuvid.so.1 / cuvidGetDecoderCaps), and adds
  optional Vulkan Video Decode hints via vulkaninfo when available. Also
  enumerates V4L2 mem2mem decoders (/dev/video*), which is how most ARM boards
  (Qualcomm Iris/Venus, Raspberry Pi, Rockchip, ...) expose video decoding.
- Optional --benchmark mode (requires `ffmpeg` in PATH): Benchmarks real-world
  hardware decode throughput (FPS & sustained Mbps) per GPU and supported
  codec using cached synthetic clips or user-supplied clips. ffmpeg startup
  time is cancelled out, and silent fallbacks to CPU decoding are detected and
  reported instead of being counted as GPU results.

Usage:
    python3 hw_av_caps.py
    python3 hw_av_caps.py --verbose
    python3 hw_av_caps.py --json
    python3 hw_av_caps.py --benchmark
    python3 hw_av_caps.py --benchmark --bench-res 4k --bench-codecs h264,hevc_10,av1_8_10
    python3 hw_av_caps.py --benchmark --bench-codecs hevc,av1 --bench-seconds 10
    python3 hw_av_caps.py --benchmark --clips-dir /path/to/clips
"""

from __future__ import annotations

import argparse
import ctypes
import errno
import glob
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


# ---------------------------------------------------------------------------
# Shared Data Model & Helpers
# ---------------------------------------------------------------------------

SUMMARY_BUCKETS = [
    ("H.264 / AVC 8-bit", "h264"),
    ("H.264 / AVC 10-bit", "h264_10"),
    ("H.265 / HEVC 8-bit", "hevc_8"),
    ("H.265 / HEVC 10-bit", "hevc_10"),
    ("H.265 / HEVC 12-bit", "hevc_12"),
    ("VP8", "vp8"),
    ("VP9 8-bit", "vp9_8"),
    ("VP9 10-bit", "vp9_10"),
    ("AV1 8/10-bit", "av1_8_10"),
    ("AV1 12-bit", "av1_12"),
    ("MPEG-2", "mpeg2"),
    ("VC-1 / WMV9", "vc1"),
]

# Family names accepted by --bench-codecs in addition to the exact bucket keys.
# "h264" stays an exact key (8-bit); use "avc" for both H.264 bit depths.
CODEC_FAMILIES: Dict[str, List[str]] = {
    "avc": ["h264", "h264_10"],
    "hevc": ["hevc_8", "hevc_10", "hevc_12"],
    "h265": ["hevc_8", "hevc_10", "hevc_12"],
    "vp9": ["vp9_8", "vp9_10"],
    "av1": ["av1_8_10", "av1_12"],
}

# Resolution tiers probed on Windows via GetVideoDecoderConfigCount (descending)
RESOLUTION_TIERS: List[Tuple[str, int, int]] = [
    ("8K", 7680, 4320),
    ("4K", 3840, 2160),
    ("1440p", 2560, 1440),
    ("1080p", 1920, 1080),
    ("720p", 1280, 720),
]

BENCH_RESOLUTIONS: Dict[str, Tuple[int, int, str]] = {
    "1080p": (1920, 1080, "30M"),
    "4k": (3840, 2160, "80M"),
}

PCI_VENDORS = {
    0x8086: "Intel",
    0x10DE: "NVIDIA",
    0x1002: "AMD",
    0x1022: "AMD",
    0x1414: "Microsoft",
    0x1AF4: "Red Hat (VirtIO)",
    0x15AD: "VMware",
    0x80EE: "VirtualBox",
}


def format_resolution_label(width: int, height: int) -> str:
    if width <= 0 or height <= 0:
        return ""
    if width >= 7680 and height >= 4320:
        tier = "8K"
    elif width >= 3840 and height >= 2160:
        tier = "4K"
    elif width >= 2560 and height >= 1440:
        tier = "1440p"
    elif width >= 1920 and height >= 1080:
        tier = "1080p"
    elif width >= 1280 and height >= 720:
        tier = "720p"
    else:
        tier = "SD"
    return f"{tier} ({width}x{height})"


@dataclass
class BucketStatus:
    supported: bool = False
    max_width: int = 0
    max_height: int = 0
    bench_fps: Optional[float] = None
    bench_mbps: Optional[float] = None
    bench_resolution: str = ""
    bench_note: str = ""

    def update(self, width: int = 0, height: int = 0) -> None:
        self.supported = True
        if (width * height) > (self.max_width * self.max_height):
            self.max_width = width
            self.max_height = height


@dataclass
class ProfileEntry:
    name: str
    raw_id: str
    formats: List[str] = field(default_factory=list)
    max_width: int = 0
    max_height: int = 0


@dataclass
class GPUVideoReport:
    name: str
    vendor: str
    backend: str
    device_id: str = ""
    driver: str = ""
    is_software: bool = False
    hwaccel_type: str = ""    # "d3d11va", "vaapi", "cuda", "v4l2m2m"
    hwaccel_device: str = ""  # DXGI index, /dev/dri/renderD*, CUDA index, or /dev/video*
    summary: Dict[str, BucketStatus] = field(default_factory=dict)
    profiles: List[ProfileEntry] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


def empty_summary() -> Dict[str, BucketStatus]:
    return {key: BucketStatus() for _, key in SUMMARY_BUCKETS}


def _run_cmd(cmd: List[str], timeout: int = 15, stdin: Any = subprocess.DEVNULL) -> Tuple[int, str, str]:
    try:
        proc = subprocess.run(
            cmd,
            stdin=stdin,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired:
        return -1, "", f"timed out after {timeout}s"
    except OSError as exc:
        return -1, "", str(exc)


# ---------------------------------------------------------------------------
# Windows Backend (DXGI + D3D11VideoDevice via ctypes)
# ---------------------------------------------------------------------------

if platform.system() == "Windows":
    from ctypes import wintypes

    class GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", ctypes.c_uint32),
            ("Data2", ctypes.c_uint16),
            ("Data3", ctypes.c_uint16),
            ("Data4", ctypes.c_ubyte * 8),
        ]

        @classmethod
        def from_str(cls, s: str) -> "GUID":
            clean = s.strip().strip("{}").replace("-", "")
            d1 = int(clean[0:8], 16)
            d2 = int(clean[8:12], 16)
            d3 = int(clean[12:16], 16)
            d4 = (ctypes.c_ubyte * 8)(*[int(clean[16 + i * 2 : 18 + i * 2], 16) for i in range(8)])
            return cls(d1, d2, d3, d4)

        def to_str(self) -> str:
            d4 = bytes(self.Data4)
            return (
                f"{self.Data1:08x}-{self.Data2:04x}-{self.Data3:04x}-"
                f"{d4[:2].hex()}-{d4[2:].hex()}"
            )

    class LUID(ctypes.Structure):
        _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]

    class DXGI_ADAPTER_DESC1(ctypes.Structure):
        _fields_ = [
            ("Description", ctypes.c_wchar * 128),
            ("VendorId", ctypes.c_uint32),
            ("DeviceId", ctypes.c_uint32),
            ("SubSysId", ctypes.c_uint32),
            ("Revision", ctypes.c_uint32),
            ("DedicatedVideoMemory", ctypes.c_size_t),
            ("DedicatedSystemMemory", ctypes.c_size_t),
            ("SharedSystemMemory", ctypes.c_size_t),
            ("AdapterLuid", LUID),
            ("Flags", ctypes.c_uint32),
        ]

    class D3D11_VIDEO_DECODER_DESC(ctypes.Structure):
        _fields_ = [
            ("Guid", GUID),
            ("SampleWidth", ctypes.c_uint32),
            ("SampleHeight", ctypes.c_uint32),
            ("OutputFormat", ctypes.c_uint32),
        ]

    IID_IDXGIFactory1 = GUID.from_str("770aae78-f26f-4dba-a829-253c83d1b387")
    IID_ID3D11VideoDevice = GUID.from_str("10ec4d5b-975a-4689-b9e4-d0aac30fe333")

    D3D_DRIVER_TYPE_UNKNOWN = 0
    D3D11_CREATE_DEVICE_VIDEO_SUPPORT = 0x800
    D3D11_SDK_VERSION = 7
    DXGI_ADAPTER_FLAG_SOFTWARE = 2
    DXGI_ERROR_NOT_FOUND = 0x887A0002

    DXGI_VIDEO_FORMATS: List[Tuple[int, str]] = [
        (103, "NV12"),       # 8-bit 4:2:0
        (104, "P010"),       # 10-bit 4:2:0
        (105, "P016"),       # 12/16-bit 4:2:0
        (106, "420_OPAQUE"), # 8-bit opaque
        (107, "YUY2"),       # 8-bit 4:2:2
        (108, "Y210"),       # 10-bit 4:2:2
        (109, "Y216"),       # 12/16-bit 4:2:2
        (100, "AYUV"),       # 8-bit 4:4:4
        (101, "Y410"),       # 10-bit 4:4:4
        (102, "Y416"),       # 12/16-bit 4:4:4
    ]
    DXGI_NAME_TO_ID = {name: fid for fid, name in DXGI_VIDEO_FORMATS}

    D3D11_DECODER_GUIDS: Dict[str, Tuple[str, List[str]]] = {
        # MPEG-1 / MPEG-2
        # IDCT / MoComp modes are only partial offload (the CPU still parses the
        # bitstream), so they are listed in --verbose but don't count as support.
        "6f3ec719-3735-42cc-8063-65cc3cb36616": ("MPEG-1 VLD", []),
        "ee27417f-5e28-4e65-beea-1d26b508adc9": ("MPEG-2 VLD", ["mpeg2"]),
        "86695f12-340e-4f04-9fd3-9253dd327460": ("MPEG-2 & MPEG-1 VLD", ["mpeg2"]),
        "bf22ad00-03ea-4690-8077-473346209b7e": ("MPEG-2 IDCT (partial offload)", []),
        "e6a9f44b-61b0-4563-9ea4-63d2a3c6fe66": ("MPEG-2 MoComp (partial offload)", []),
        # VC-1 / WMV9
        "1b81bea3-a0c7-11d3-b984-00c04f2e73c5": ("VC-1 VLD", ["vc1"]),
        "1b81bea4-a0c7-11d3-b984-00c04f2e73c5": ("VC-1 VLD (2010)", ["vc1"]),
        "1b81be94-a0c7-11d3-b984-00c04f2e73c5": ("WMV9 IDCT (partial offload)", []),
        # H.264 / AVC
        "1b81be68-a0c7-11d3-b984-00c04f2e73c5": ("H.264 VLD (NoFGT)", ["h264"]),
        "1b81be69-a0c7-11d3-b984-00c04f2e73c5": ("H.264 VLD (FGT)", ["h264"]),
        "d79be8da-0cf1-4c81-b82a-69a4e236f43d": ("H.264 VLD Stereo Progressive", ["h264"]),
        "f9aaccbb-c2b6-4cfc-8779-5707b1760552": ("H.264 VLD Stereo", ["h264"]),
        "705b9d82-76cf-49d6-b7e6-ac8872db013c": ("H.264 VLD Multiview", ["h264"]),
        # H.265 / HEVC
        "5b11d51b-2f4c-4452-bcc3-09f2a1160cc0": ("HEVC VLD Main (8-bit 4:2:0)", ["hevc_8"]),
        "107af0e0-ef1a-4d19-aba8-67a163073d13": ("HEVC VLD Main10 (10-bit 4:2:0)", ["hevc_10"]),
        "1a72925f-0c2c-4f15-96fb-b17d1473603f": ("HEVC VLD Main12 (12-bit 4:2:0)", ["hevc_12"]),
        "0bac4fe5-1532-4429-a854-f84de04953db": ("HEVC VLD Main10 4:2:2", ["hevc_10"]),
        "55bcac81-f311-4093-a7d0-1cbc0b849bee": ("HEVC VLD Main12 4:2:2", ["hevc_12"]),
        "4008018f-f537-4b36-98cf-61af8a2c1a33": ("HEVC VLD Main 4:4:4 (8-bit)", ["hevc_8"]),
        "0dabeffa-4458-4602-bc03-0795659d617c": ("HEVC VLD Main10 4:4:4", ["hevc_10"]),
        "9798634d-fe9d-48e5-b4da-dbec45b3df01": ("HEVC VLD Main12 4:4:4", ["hevc_12"]),
        # VP8
        "90b899ea-3a62-4705-88b3-8df04b2744e7": ("VP8 VLD (8-bit)", ["vp8"]),
        # VP9
        "463707f8-a1d0-4585-876d-83aa6d60b89e": ("VP9 VLD Profile 0 (8-bit)", ["vp9_8"]),
        "a4c749ef-6ecf-48aa-8448-50a7a1165ff7": ("VP9 VLD Profile 2 (10-bit)", ["vp9_10"]),
        # AV1
        "b8be4ccb-cf53-46ba-8d59-d6b8a6da5d2a": ("AV1 VLD Profile 0 (8/10-bit 4:2:0)", ["av1_8_10"]),
        "6936ff0f-45b1-4163-9cc1-646ef6946108": ("AV1 VLD Profile 1 (8/10-bit 4:4:4)", ["av1_8_10"]),
        "0c5f2aa1-e541-4089-bb7b-98110a19d7c8": ("AV1 VLD Profile 2 (8/10/12-bit)", ["av1_8_10", "av1_12"]),
        "17127009-a00f-4ce1-994e-bf4081f6f3f0": ("AV1 VLD 12-bit Profile 2", ["av1_12"]),
        "2d80bed6-9cac-4835-9e91-327bbc4f9ee8": ("AV1 VLD 12-bit Profile 2 4:2:0", ["av1_12"]),
        # MJPEG
        "725cb506-0c29-43c4-9440-8e9397903a04": ("MJPEG VLD 4:2:0", []),
        "5b77b9cd-1a35-4c30-9fd8-ef4b60c035dd": ("MJPEG VLD 4:2:2", []),
        "d95161f9-0d44-47e6-bcf5-1bfbfb268f97": ("MJPEG VLD 4:4:4", []),
        "c91748d5-fd18-4aca-9db3-3a6634ab547d": ("MJPEG VLD 4:4:4:4", []),
    }

    def _com_vtable_fn(obj_ptr: ctypes.c_void_p, index: int, restype: Any, *argtypes: Any):
        vtable_ptr = ctypes.cast(obj_ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        fn_addr = vtable_ptr[index]
        return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(fn_addr)

    def _com_release(obj_ptr: Optional[ctypes.c_void_p]) -> None:
        if obj_ptr and obj_ptr.value:
            release = _com_vtable_fn(obj_ptr, 2, ctypes.c_ulong)
            release(obj_ptr)

    def _probe_d3d11_max_resolution(
        video_dev: ctypes.c_void_p,
        get_cfg_count: Any,
        guid: GUID,
        supported_fmts: List[str],
    ) -> Tuple[int, int]:
        if not supported_fmts:
            return 0, 0
        preferred = ["P010", "NV12", "P016", "Y210", "Y410", "YUY2", "AYUV", "420_OPAQUE"]
        probe_fmt_ids = [DXGI_NAME_TO_ID[f] for f in preferred if f in supported_fmts]
        if not probe_fmt_ids:
            probe_fmt_ids = [DXGI_NAME_TO_ID[supported_fmts[0]]]

        for _, width, height in RESOLUTION_TIERS:
            for fmt_id in probe_fmt_ids[:2]:
                vdesc = D3D11_VIDEO_DECODER_DESC(guid, width, height, fmt_id)
                cfg_count = ctypes.c_uint32(0)
                hr = get_cfg_count(video_dev, ctypes.byref(vdesc), ctypes.byref(cfg_count))
                if hr == 0 and cfg_count.value > 0:
                    return width, height
        return 0, 0

    def query_windows_gpus(include_software: bool = False) -> List[GPUVideoReport]:
        dxgi = ctypes.WinDLL("dxgi.dll")
        d3d11 = ctypes.WinDLL("d3d11.dll")

        CreateDXGIFactory1 = dxgi.CreateDXGIFactory1
        CreateDXGIFactory1.argtypes = [ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p)]
        CreateDXGIFactory1.restype = ctypes.c_uint32

        D3D11CreateDevice = d3d11.D3D11CreateDevice
        D3D11CreateDevice.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        D3D11CreateDevice.restype = ctypes.c_uint32

        factory = ctypes.c_void_p()
        hr = CreateDXGIFactory1(ctypes.byref(IID_IDXGIFactory1), ctypes.byref(factory))
        if hr != 0:
            raise RuntimeError(f"CreateDXGIFactory1 failed with HRESULT 0x{hr:08X}")

        reports: List[GPUVideoReport] = []
        try:
            enum_adapters1 = _com_vtable_fn(
                factory, 12, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)
            )
            idx = 0
            while True:
                adapter = ctypes.c_void_p()
                hr = enum_adapters1(factory, idx, ctypes.byref(adapter))
                if hr == DXGI_ERROR_NOT_FOUND or hr != 0:
                    break
                adapter_idx = idx
                idx += 1

                try:
                    get_desc1 = _com_vtable_fn(
                        adapter, 10, ctypes.c_uint32, ctypes.POINTER(DXGI_ADAPTER_DESC1)
                    )
                    desc = DXGI_ADAPTER_DESC1()
                    if get_desc1(adapter, ctypes.byref(desc)) != 0:
                        continue

                    is_sw = bool(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)
                    if is_sw and not include_software:
                        continue

                    vendor = PCI_VENDORS.get(desc.VendorId, f"0x{desc.VendorId:04X}")
                    report = GPUVideoReport(
                        name=desc.Description.strip(),
                        vendor=vendor,
                        backend="D3D11 Video (DXVA)",
                        device_id=f"PCI\\VEN_{desc.VendorId:04X}&DEV_{desc.DeviceId:04X}",
                        is_software=is_sw,
                        hwaccel_type="d3d11va" if not is_sw else "",
                        hwaccel_device=str(adapter_idx) if not is_sw else "",
                        summary=empty_summary(),
                    )
                    # D3D11 defines no H.264 High 10 profile, so it can't be answered here.
                    report.summary.pop("h264_10", None)

                    device = ctypes.c_void_p()
                    context = ctypes.c_void_p()
                    feature_level = ctypes.c_uint32()

                    hr_dev = D3D11CreateDevice(
                        adapter,
                        D3D_DRIVER_TYPE_UNKNOWN,
                        None,
                        D3D11_CREATE_DEVICE_VIDEO_SUPPORT,
                        None,
                        0,
                        D3D11_SDK_VERSION,
                        ctypes.byref(device),
                        ctypes.byref(feature_level),
                        ctypes.byref(context),
                    )
                    if hr_dev != 0:
                        hr_dev = D3D11CreateDevice(
                            adapter,
                            D3D_DRIVER_TYPE_UNKNOWN,
                            None,
                            0,
                            None,
                            0,
                            D3D11_SDK_VERSION,
                            ctypes.byref(device),
                            ctypes.byref(feature_level),
                            ctypes.byref(context),
                        )

                    if hr_dev != 0 or not device.value:
                        report.notes.append(f"Could not create D3D11 device (HRESULT 0x{hr_dev:08X}).")
                        reports.append(report)
                        continue

                    try:
                        qi = _com_vtable_fn(
                            device, 0, ctypes.c_uint32, ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p)
                        )
                        video_dev = ctypes.c_void_p()
                        hr_qi = qi(device, ctypes.byref(IID_ID3D11VideoDevice), ctypes.byref(video_dev))
                        if hr_qi != 0 or not video_dev.value:
                            report.notes.append("ID3D11VideoDevice not supported on this adapter.")
                            reports.append(report)
                            continue

                        try:
                            get_count = _com_vtable_fn(video_dev, 11, ctypes.c_uint32)
                            get_profile = _com_vtable_fn(
                                video_dev, 12, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(GUID)
                            )
                            check_fmt = _com_vtable_fn(
                                video_dev,
                                13,
                                ctypes.c_uint32,
                                ctypes.POINTER(GUID),
                                ctypes.c_uint32,
                                ctypes.POINTER(ctypes.c_int32),
                            )
                            get_cfg_count = _com_vtable_fn(
                                video_dev,
                                14,
                                ctypes.c_uint32,
                                ctypes.POINTER(D3D11_VIDEO_DECODER_DESC),
                                ctypes.POINTER(ctypes.c_uint32),
                            )

                            count = get_count(video_dev)
                            for p_idx in range(count):
                                guid = GUID()
                                if get_profile(video_dev, p_idx, ctypes.byref(guid)) != 0:
                                    continue
                                g_str = guid.to_str()

                                supported_fmts: List[str] = []
                                for fmt_id, fmt_name in DXGI_VIDEO_FORMATS:
                                    is_ok = ctypes.c_int32(0)
                                    if check_fmt(video_dev, ctypes.byref(guid), fmt_id, ctypes.byref(is_ok)) == 0 and is_ok.value:
                                        supported_fmts.append(fmt_name)

                                max_w, max_h = _probe_d3d11_max_resolution(
                                    video_dev, get_cfg_count, guid, supported_fmts
                                )

                                if g_str in D3D11_DECODER_GUIDS:
                                    friendly, buckets = D3D11_DECODER_GUIDS[g_str]
                                    for b in buckets:
                                        report.summary[b].update(max_w, max_h)
                                else:
                                    friendly = f"Vendor/Unknown ({g_str})"

                                report.profiles.append(
                                    ProfileEntry(
                                        name=friendly,
                                        raw_id=g_str,
                                        formats=supported_fmts,
                                        max_width=max_w,
                                        max_height=max_h,
                                    )
                                )
                        finally:
                            _com_release(video_dev)
                    finally:
                        _com_release(context)
                        _com_release(device)

                    reports.append(report)
                finally:
                    _com_release(adapter)
        finally:
            _com_release(factory)

        return reports


# ---------------------------------------------------------------------------
# Linux Backends: VA-API (libva ctypes + vainfo) & NVIDIA NVDEC (libnvcuvid)
# ---------------------------------------------------------------------------

VA_PROFILE_MAP: Dict[int, Tuple[str, List[str]]] = {
    0: ("VAProfileMPEG2Simple", ["mpeg2"]),
    1: ("VAProfileMPEG2Main", ["mpeg2"]),
    5: ("VAProfileH264Baseline", ["h264"]),
    6: ("VAProfileH264Main", ["h264"]),
    7: ("VAProfileH264High", ["h264"]),
    8: ("VAProfileVC1Simple", ["vc1"]),
    9: ("VAProfileVC1Main", ["vc1"]),
    10: ("VAProfileVC1Advanced", ["vc1"]),
    12: ("VAProfileJPEGBaseline", []),
    13: ("VAProfileH264ConstrainedBaseline", ["h264"]),
    14: ("VAProfileVP8Version0_3", ["vp8"]),
    15: ("VAProfileH264MultiviewHigh", ["h264"]),
    16: ("VAProfileH264StereoHigh", ["h264"]),
    17: ("VAProfileHEVCMain", ["hevc_8"]),
    18: ("VAProfileHEVCMain10", ["hevc_10"]),
    19: ("VAProfileVP9Profile0", ["vp9_8"]),
    20: ("VAProfileVP9Profile1", ["vp9_8"]),
    21: ("VAProfileVP9Profile2", ["vp9_10"]),
    22: ("VAProfileVP9Profile3", ["vp9_10"]),
    23: ("VAProfileHEVCMain12", ["hevc_12"]),
    24: ("VAProfileHEVCMain422_10", ["hevc_10"]),
    25: ("VAProfileHEVCMain422_12", ["hevc_12"]),
    26: ("VAProfileHEVCMain444", ["hevc_8"]),
    27: ("VAProfileHEVCMain444_10", ["hevc_10"]),
    28: ("VAProfileHEVCMain444_12", ["hevc_12"]),
    29: ("VAProfileHEVCSccMain", ["hevc_8"]),
    30: ("VAProfileHEVCSccMain10", ["hevc_10"]),
    31: ("VAProfileHEVCSccMain444", ["hevc_8"]),
    32: ("VAProfileAV1Profile0", ["av1_8_10"]),
    33: ("VAProfileAV1Profile1", ["av1_8_10"]),
    34: ("VAProfileHEVCSccMain444_10", ["hevc_10"]),
    36: ("VAProfileH264High10", ["h264_10"]),
}

VA_NAME_TO_BUCKETS: Dict[str, List[str]] = {
    name: buckets for name, buckets in VA_PROFILE_MAP.values()
}

VA_ENTRYPOINT_VLD = 1
VA_CONFIG_ATTRIB_MAX_PIC_WIDTH = 18
VA_CONFIG_ATTRIB_MAX_PIC_HEIGHT = 19
VA_ATTRIB_NOT_SUPPORTED = 0x80000000


class VAConfigAttrib(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("value", ctypes.c_uint)]


class CUVIDDECODECAPS(ctypes.Structure):
    _fields_ = [
        ("eCodecType", ctypes.c_int),
        ("eChromaFormat", ctypes.c_int),
        ("nBitDepthMinus8", ctypes.c_uint),
        ("reserved1", ctypes.c_uint * 3),
        ("bIsSupported", ctypes.c_ubyte),
        ("nNumNVDECs", ctypes.c_ubyte),
        ("nOutputFormatMask", ctypes.c_ushort),
        ("nMaxWidth", ctypes.c_uint),
        ("nMaxHeight", ctypes.c_uint),
        ("nMaxMBCount", ctypes.c_uint),
        ("nMinWidth", ctypes.c_ushort),
        ("nMinHeight", ctypes.c_ushort),
        ("reserved3", ctypes.c_uint * 11),
    ]


NVDEC_PROBES: List[Tuple[int, str, int, int, str, List[str]]] = [
    (1, "MPEG-2", 0, 1, "4:2:0", ["mpeg2"]),
    (3, "VC-1", 0, 1, "4:2:0", ["vc1"]),
    (4, "H.264 / AVC", 0, 1, "4:2:0", ["h264"]),
    (4, "H.264 / AVC", 2, 1, "4:2:0", ["h264_10"]),
    (4, "H.264 / AVC", 0, 2, "4:2:2", ["h264"]),
    (4, "H.264 / AVC", 2, 2, "4:2:2", ["h264_10"]),
    (8, "H.265 / HEVC", 0, 1, "4:2:0", ["hevc_8"]),
    (8, "H.265 / HEVC", 2, 1, "4:2:0", ["hevc_10"]),
    (8, "H.265 / HEVC", 4, 1, "4:2:0", ["hevc_12"]),
    (8, "H.265 / HEVC", 0, 2, "4:2:2", ["hevc_8"]),
    (8, "H.265 / HEVC", 2, 2, "4:2:2", ["hevc_10"]),
    (8, "H.265 / HEVC", 0, 3, "4:4:4", ["hevc_8"]),
    (8, "H.265 / HEVC", 2, 3, "4:4:4", ["hevc_10"]),
    (8, "H.265 / HEVC", 4, 3, "4:4:4", ["hevc_12"]),
    (9, "VP8", 0, 1, "4:2:0", ["vp8"]),
    (10, "VP9", 0, 1, "4:2:0", ["vp9_8"]),
    (10, "VP9", 2, 1, "4:2:0", ["vp9_10"]),
    (10, "VP9", 4, 1, "4:2:0", ["vp9_10"]),
    (11, "AV1", 0, 1, "4:2:0", ["av1_8_10"]),
    (11, "AV1", 2, 1, "4:2:0", ["av1_8_10"]),
    (11, "AV1", 0, 3, "4:4:4", ["av1_8_10"]),
    (11, "AV1", 2, 3, "4:4:4", ["av1_8_10"]),
    (11, "AV1", 4, 1, "4:2:0", ["av1_12"]),
]


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return ""


# Device tree vendor prefixes (ARM boards have no PCI IDs)
DT_VENDORS = {
    "qcom": "Qualcomm", "rockchip": "Rockchip", "brcm": "Broadcom", "raspberrypi": "Raspberry Pi",
    "arm": "Arm", "mediatek": "MediaTek", "amlogic": "Amlogic", "allwinner": "Allwinner",
    "samsung": "Samsung", "fsl": "NXP", "nxp": "NXP", "nvidia": "NVIDIA", "apple": "Apple",
    "ti": "TI", "img": "Imagination", "starfive": "StarFive",
}


def _describe_dt_device(dev_dir: Path) -> Tuple[str, str, str]:
    """Return (vendor, device tree compatible string, kernel driver) for a non-PCI device."""
    compatible = driver = ""
    for line in _read_text(dev_dir / "uevent").splitlines():
        if line.startswith("OF_COMPATIBLE_0="):
            compatible = line.split("=", 1)[1].strip()
        elif line.startswith("DRIVER="):
            driver = line.split("=", 1)[1].strip()
    return DT_VENDORS.get(compatible.split(",")[0], ""), compatible, driver


def _describe_linux_drm_node(render_path: str) -> Tuple[str, str, str, str, str]:
    node_name = os.path.basename(render_path)
    dev_dir = Path("/sys/class/drm") / node_name / "device"

    vendor_hex = _read_text(dev_dir / "vendor")
    device_hex = _read_text(dev_dir / "device")
    uevent = _read_text(dev_dir / "uevent")

    driver = ""
    pci_slot = ""
    for line in uevent.splitlines():
        if line.startswith("DRIVER="):
            driver = line.split("=", 1)[1].strip()
        elif line.startswith("PCI_SLOT_NAME="):
            pci_slot = line.split("=", 1)[1].strip()

    vendor_int = int(vendor_hex, 16) if vendor_hex.startswith("0x") else 0
    vendor = PCI_VENDORS.get(vendor_int, vendor_hex or "Unknown")
    pci_id = f"{vendor_hex}:{device_hex}" if vendor_hex and device_hex else node_name

    friendly = ""
    if pci_slot and shutil.which("lspci"):
        rc, out, _ = _run_cmd(["lspci", "-s", pci_slot])
        if rc == 0 and out.strip():
            parts = out.strip().split(": ", 1)
            friendly = parts[1].strip() if len(parts) == 2 else out.strip()

    dt_vendor, compatible, _ = _describe_dt_device(dev_dir)
    if not vendor_hex and compatible:
        vendor = dt_vendor or "Unknown"
        pci_id = compatible
        friendly = f"{vendor} graphics [{render_path}]"
    elif not friendly:
        friendly = f"{vendor} GPU ({pci_id}) [{render_path}]"
    else:
        friendly = f"{friendly} [{render_path}]"

    return friendly, vendor, pci_id, driver, pci_slot.lower()


def _query_vaapi_ctypes(render_path: str) -> Optional[Tuple[str, List[ProfileEntry], Dict[str, BucketStatus]]]:
    # Errors only: failures are reported in the notes instead of libva's own chatter
    os.environ.setdefault("LIBVA_MESSAGING_LEVEL", "1")
    try:
        libva = ctypes.CDLL("libva.so.2")
        libva_drm = ctypes.CDLL("libva-drm.so.2")
    except OSError:
        return None

    try:
        fd = os.open(render_path, os.O_RDWR)
    except OSError:
        return None

    display = None
    try:
        libva_drm.vaGetDisplayDRM.argtypes = [ctypes.c_int]
        libva_drm.vaGetDisplayDRM.restype = ctypes.c_void_p

        libva.vaInitialize.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        libva.vaInitialize.restype = ctypes.c_int

        libva.vaTerminate.argtypes = [ctypes.c_void_p]
        libva.vaTerminate.restype = ctypes.c_int

        libva.vaQueryVendorString.argtypes = [ctypes.c_void_p]
        libva.vaQueryVendorString.restype = ctypes.c_char_p

        libva.vaMaxNumProfiles.argtypes = [ctypes.c_void_p]
        libva.vaMaxNumProfiles.restype = ctypes.c_int

        libva.vaMaxNumEntrypoints.argtypes = [ctypes.c_void_p]
        libva.vaMaxNumEntrypoints.restype = ctypes.c_int

        libva.vaQueryConfigProfiles.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        libva.vaQueryConfigProfiles.restype = ctypes.c_int

        libva.vaQueryConfigEntrypoints.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        libva.vaQueryConfigEntrypoints.restype = ctypes.c_int

        libva.vaGetConfigAttributes.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(VAConfigAttrib),
            ctypes.c_int,
        ]
        libva.vaGetConfigAttributes.restype = ctypes.c_int

        display = libva_drm.vaGetDisplayDRM(fd)
        if not display:
            return None

        major, minor = ctypes.c_int(0), ctypes.c_int(0)
        if libva.vaInitialize(display, ctypes.byref(major), ctypes.byref(minor)) != 0:
            return None

        vendor_bytes = libva.vaQueryVendorString(display)
        va_driver = vendor_bytes.decode("utf-8", errors="replace") if vendor_bytes else "libva"

        max_profiles = libva.vaMaxNumProfiles(display)
        max_eps = libva.vaMaxNumEntrypoints(display)
        if max_profiles <= 0 or max_eps <= 0:
            return va_driver, [], empty_summary()

        profiles_arr = (ctypes.c_int * max_profiles)()
        num_profiles = ctypes.c_int(0)
        if libva.vaQueryConfigProfiles(display, profiles_arr, ctypes.byref(num_profiles)) != 0:
            return va_driver, [], empty_summary()

        eps_arr = (ctypes.c_int * max_eps)()
        summary = empty_summary()
        entries: List[ProfileEntry] = []

        for i in range(num_profiles.value):
            prof_id = profiles_arr[i]
            num_eps = ctypes.c_int(0)
            if libva.vaQueryConfigEntrypoints(display, prof_id, eps_arr, ctypes.byref(num_eps)) != 0:
                continue
            if not any(eps_arr[j] == VA_ENTRYPOINT_VLD for j in range(num_eps.value)):
                continue

            attribs = (VAConfigAttrib * 2)(
                VAConfigAttrib(VA_CONFIG_ATTRIB_MAX_PIC_WIDTH, 0),
                VAConfigAttrib(VA_CONFIG_ATTRIB_MAX_PIC_HEIGHT, 0),
            )
            max_w, max_h = 0, 0
            if libva.vaGetConfigAttributes(display, prof_id, VA_ENTRYPOINT_VLD, attribs, 2) == 0:
                if attribs[0].value != VA_ATTRIB_NOT_SUPPORTED and attribs[0].value < 65536:
                    max_w = int(attribs[0].value)
                if attribs[1].value != VA_ATTRIB_NOT_SUPPORTED and attribs[1].value < 65536:
                    max_h = int(attribs[1].value)

            if prof_id in VA_PROFILE_MAP:
                prof_name, buckets = VA_PROFILE_MAP[prof_id]
                for b in buckets:
                    summary[b].update(max_w, max_h)
            else:
                prof_name = f"VAProfile({prof_id})"

            entries.append(
                ProfileEntry(
                    name=prof_name,
                    raw_id=str(prof_id),
                    formats=["VLD"],
                    max_width=max_w,
                    max_height=max_h,
                )
            )

        return va_driver, entries, summary
    finally:
        if display:
            try:
                libva.vaTerminate(display)
            except Exception:
                pass
        os.close(fd)


def _query_vaapi_vainfo(render_path: str) -> Optional[Tuple[str, List[ProfileEntry], Dict[str, BucketStatus]]]:
    if not shutil.which("vainfo"):
        return None
    rc, out, _ = _run_cmd(["vainfo", "--display", "drm", "--device", render_path])
    if rc != 0:
        return None

    va_driver = "vainfo"
    summary = empty_summary()
    entries: List[ProfileEntry] = []

    for line in out.splitlines():
        if "Driver version:" in line:
            va_driver = line.split("Driver version:", 1)[1].strip()
        m = re.match(r"^\s*(VAProfile\w+)\s*:\s*VAEntrypointVLD\b", line)
        if m:
            prof_name = m.group(1)
            for b in VA_NAME_TO_BUCKETS.get(prof_name, []):
                summary[b].update(0, 0)
            entries.append(ProfileEntry(name=prof_name, raw_id=prof_name, formats=["VLD"]))

    return va_driver, entries, summary


def _query_linux_nvdec() -> Dict[str, GPUVideoReport]:
    try:
        libcuda = ctypes.CDLL("libcuda.so.1")
        libnvcuvid = ctypes.CDLL("libnvcuvid.so.1")
    except OSError:
        return {}

    cuInit = libcuda.cuInit
    cuInit.argtypes = [ctypes.c_uint]
    cuInit.restype = ctypes.c_int

    cuDeviceGetCount = libcuda.cuDeviceGetCount
    cuDeviceGetCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
    cuDeviceGetCount.restype = ctypes.c_int

    cuDeviceGet = libcuda.cuDeviceGet
    cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    cuDeviceGet.restype = ctypes.c_int

    cuDeviceGetName = libcuda.cuDeviceGetName
    cuDeviceGetName.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    cuDeviceGetName.restype = ctypes.c_int

    cuDeviceGetPCIBusId = libcuda.cuDeviceGetPCIBusId
    cuDeviceGetPCIBusId.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    cuDeviceGetPCIBusId.restype = ctypes.c_int

    cuCtxCreate = getattr(libcuda, "cuCtxCreate_v2", getattr(libcuda, "cuCtxCreate", None))
    cuCtxDestroy = getattr(libcuda, "cuCtxDestroy_v2", getattr(libcuda, "cuCtxDestroy", None))
    if cuCtxCreate is None or cuCtxDestroy is None:
        return {}

    cuCtxCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_int]
    cuCtxCreate.restype = ctypes.c_int

    cuCtxDestroy.argtypes = [ctypes.c_void_p]
    cuCtxDestroy.restype = ctypes.c_int

    cuvidGetDecoderCaps = libnvcuvid.cuvidGetDecoderCaps
    cuvidGetDecoderCaps.argtypes = [ctypes.POINTER(CUVIDDECODECAPS)]
    cuvidGetDecoderCaps.restype = ctypes.c_int

    if cuInit(0) != 0:
        return {}

    count = ctypes.c_int(0)
    if cuDeviceGetCount(ctypes.byref(count)) != 0 or count.value <= 0:
        return {}

    results: Dict[str, GPUVideoReport] = {}
    for idx in range(count.value):
        dev = ctypes.c_int(0)
        if cuDeviceGet(ctypes.byref(dev), idx) != 0:
            continue

        name_buf = ctypes.create_string_buffer(256)
        cuDeviceGetName(name_buf, 256, dev)
        gpu_name = name_buf.value.decode("utf-8", errors="replace").strip() or f"NVIDIA GPU #{idx}"

        pci_buf = ctypes.create_string_buffer(64)
        cuDeviceGetPCIBusId(pci_buf, 64, dev)
        pci_slot = pci_buf.value.decode("utf-8", errors="replace").strip().lower()

        ctx = ctypes.c_void_p()
        if cuCtxCreate(ctypes.byref(ctx), 0, dev) != 0:
            continue

        try:
            summary = empty_summary()
            profiles: List[ProfileEntry] = []
            num_nvdecs = 0

            for codec_id, codec_label, bd_minus8, chroma_id, chroma_label, buckets in NVDEC_PROBES:
                caps = CUVIDDECODECAPS()
                caps.eCodecType = codec_id
                caps.eChromaFormat = chroma_id
                caps.nBitDepthMinus8 = bd_minus8

                if cuvidGetDecoderCaps(ctypes.byref(caps)) == 0 and caps.bIsSupported:
                    bit_depth = 8 + bd_minus8
                    max_w = int(caps.nMaxWidth)
                    max_h = int(caps.nMaxHeight)
                    if caps.nNumNVDECs > num_nvdecs:
                        num_nvdecs = int(caps.nNumNVDECs)

                    for b in buckets:
                        summary[b].update(max_w, max_h)

                    profiles.append(
                        ProfileEntry(
                            name=f"{codec_label} ({bit_depth}-bit {chroma_label})",
                            raw_id=f"codec={codec_id},chroma={chroma_id},bd={bit_depth}",
                            formats=[f"{bit_depth}-bit {chroma_label}"],
                            max_width=max_w,
                            max_height=max_h,
                        )
                    )

            driver_info = "NVIDIA NVDEC (libnvcuvid)"
            if num_nvdecs > 0:
                driver_info += f", {num_nvdecs} NVDEC engine(s)"

            results[pci_slot or f"cuda:{idx}"] = GPUVideoReport(
                name=gpu_name,
                vendor="NVIDIA",
                backend="NVDEC (CUDA / libnvcuvid)",
                device_id=pci_slot or f"cuda:{idx}",
                driver=driver_info,
                hwaccel_type="cuda",
                hwaccel_device=str(idx),
                summary=summary,
                profiles=profiles,
            )
        finally:
            cuCtxDestroy(ctx)

    return results


class V4L2Capability(ctypes.Structure):
    _fields_ = [
        ("driver", ctypes.c_char * 16),
        ("card", ctypes.c_char * 32),
        ("bus_info", ctypes.c_char * 32),
        ("version", ctypes.c_uint32),
        ("capabilities", ctypes.c_uint32),
        ("device_caps", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 3),
    ]


class V4L2FmtDesc(ctypes.Structure):
    _fields_ = [
        ("index", ctypes.c_uint32),
        ("type", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("description", ctypes.c_char * 32),
        ("pixelformat", ctypes.c_uint32),
        ("mbus_code", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 3),
    ]


class V4L2FrmSizeEnum(ctypes.Structure):
    # "size" is a union: discrete = (w, h), stepwise = (min_w, max_w, step_w, min_h, max_h, step_h)
    _fields_ = [
        ("index", ctypes.c_uint32),
        ("pixel_format", ctypes.c_uint32),
        ("type", ctypes.c_uint32),
        ("size", ctypes.c_uint32 * 6),
        ("reserved", ctypes.c_uint32 * 2),
    ]


class V4L2QueryCtrl(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_uint32),
        ("type", ctypes.c_uint32),
        ("name", ctypes.c_char * 32),
        ("minimum", ctypes.c_int32),
        ("maximum", ctypes.c_int32),
        ("step", ctypes.c_int32),
        ("default_value", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 2),
    ]


class V4L2QueryMenu(ctypes.Structure):
    # The kernel marks this packed, but every field is 4-byte aligned, so the layout is the same
    _fields_ = [
        ("id", ctypes.c_uint32),
        ("index", ctypes.c_uint32),
        ("name", ctypes.c_char * 32),
        ("reserved", ctypes.c_uint32),
    ]


def _v4l2_ioctl_nr(direction: int, nr: int, struct_type: Any) -> int:
    return (direction << 30) | (ctypes.sizeof(struct_type) << 16) | (ord("V") << 8) | nr


VIDIOC_QUERYCAP = _v4l2_ioctl_nr(2, 0, V4L2Capability)
VIDIOC_ENUM_FMT = _v4l2_ioctl_nr(3, 2, V4L2FmtDesc)
VIDIOC_QUERYCTRL = _v4l2_ioctl_nr(3, 36, V4L2QueryCtrl)
VIDIOC_QUERYMENU = _v4l2_ioctl_nr(3, 37, V4L2QueryMenu)
VIDIOC_ENUM_FRAMESIZES = _v4l2_ioctl_nr(3, 74, V4L2FrmSizeEnum)

V4L2_CAP_VIDEO_M2M_MPLANE = 0x00004000
V4L2_CAP_VIDEO_M2M = 0x00008000
V4L2_CAP_DEVICE_CAPS = 0x80000000
V4L2_BUF_TYPE_VIDEO_OUTPUT = 2          # for a decoder, "output" is the compressed input
V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE = 10
V4L2_CTRL_FLAG_DISABLED = 0x0001

_V4L2_CID_CODEC = 0x00990900
V4L2_H264_PROFILES = (_V4L2_CID_CODEC + 363, {
    **{i: "h264" for i in (0, 1, 2, 3, 4, 12, 13, 15, 16, 17)}, 5: "h264_10", 8: "h264_10"})
V4L2_HEVC_PROFILES = (_V4L2_CID_CODEC + 615, {0: "hevc_8", 1: "hevc_8", 2: "hevc_10"})
V4L2_VP9_PROFILES = (_V4L2_CID_CODEC + 512, {0: "vp9_8", 1: "vp9_8", 2: "vp9_10", 3: "vp9_10"})

# fourcc -> (label, stateless API?, always-present buckets, profile control for the rest)
V4L2_CODED_FORMATS: Dict[str, Tuple[str, bool, List[str], Optional[Tuple[int, Dict[int, str]]]]] = {
    "H264": ("H.264 / AVC", False, ["h264"], V4L2_H264_PROFILES),
    "AVC1": ("H.264 / AVC (no start codes)", False, ["h264"], V4L2_H264_PROFILES),
    "HEVC": ("H.265 / HEVC", False, ["hevc_8"], V4L2_HEVC_PROFILES),
    "VP80": ("VP8", False, ["vp8"], None),
    "VP90": ("VP9", False, ["vp9_8"], V4L2_VP9_PROFILES),
    "AV01": ("AV1", False, ["av1_8_10"], None),
    "MPG2": ("MPEG-2", False, ["mpeg2"], None),
    "VC1G": ("VC-1 (Annex G)", False, ["vc1"], None),
    "VC1L": ("VC-1 (Annex L)", False, ["vc1"], None),
    "S264": ("H.264 / AVC", True, ["h264"], V4L2_H264_PROFILES),
    "S265": ("H.265 / HEVC", True, ["hevc_8"], V4L2_HEVC_PROFILES),
    "VP8F": ("VP8", True, ["vp8"], None),
    "VP9F": ("VP9", True, ["vp9_8"], V4L2_VP9_PROFILES),
    "AV1F": ("AV1", True, ["av1_8_10"], None),
    "MG2S": ("MPEG-2", True, ["mpeg2"], None),
}


def _v4l2_max_size(ioctl: Any, fd: int, pixelformat: int) -> Tuple[int, int]:
    best = (0, 0)
    for index in range(256):
        fs = V4L2FrmSizeEnum(index=index, pixel_format=pixelformat)
        try:
            ioctl(fd, VIDIOC_ENUM_FRAMESIZES, fs)
        except OSError:
            break
        if fs.type != 1:  # continuous or stepwise: a single entry describes the range
            return int(fs.size[1]), int(fs.size[4])
        if fs.size[0] * fs.size[1] > best[0] * best[1]:
            best = (int(fs.size[0]), int(fs.size[1]))
    return best


def _v4l2_profiles(ioctl: Any, fd: int, control_id: int) -> Optional[List[Tuple[int, str]]]:
    """Return the driver's selectable codec profiles, or None if it doesn't expose them."""
    ctrl = V4L2QueryCtrl(id=control_id)
    try:
        ioctl(fd, VIDIOC_QUERYCTRL, ctrl)
    except OSError:
        return None
    if ctrl.flags & V4L2_CTRL_FLAG_DISABLED:
        return None
    found: List[Tuple[int, str]] = []
    for index in range(max(0, ctrl.minimum), min(ctrl.maximum, 63) + 1):
        menu = V4L2QueryMenu(id=control_id, index=index)
        try:
            ioctl(fd, VIDIOC_QUERYMENU, menu)
        except OSError:
            continue  # gaps in the menu are profiles the hardware lacks
        found.append((index, menu.name.decode("utf-8", errors="replace")))
    return found


def _query_v4l2_decoder(node: str) -> Optional[GPUVideoReport]:
    """Describe one /dev/video* node, or return None if it isn't a video decoder."""
    from fcntl import ioctl

    sys_dir = Path("/sys/class/video4linux") / os.path.basename(node)
    sys_name = _read_text(sys_dir / "name")
    vendor, compatible, kdriver = _describe_dt_device(sys_dir / "device")
    report = GPUVideoReport(
        name=f"{sys_name or 'V4L2 device'} [{node}]",
        vendor=vendor or "Unknown",
        backend="V4L2 mem2mem",
        device_id=compatible or node,
        driver=kdriver,
        summary=empty_summary(),
    )

    try:
        fd = os.open(node, os.O_RDWR | os.O_NONBLOCK)
    except OSError as exc:
        # Can't tell what it is without opening it, so only report likely codec devices
        if not re.search(r"dec|codec|iris|venus|vpu|hantro|vdec", f"{sys_name} {kdriver}", re.I) \
                or re.search(r"enc", sys_name, re.I):
            return None
        if exc.errno in (errno.EACCES, errno.EPERM):
            report.notes.append(f"No permission to open {node}. Run: sudo usermod -aG video $USER, then log in again.")
        else:
            report.notes.append(
                f"The driver is loaded but the decoder failed to start ({exc.strerror}). "
                f"This is usually a kernel or firmware problem; check: sudo dmesg | grep -iE '{kdriver or 'video'}|firmware'"
            )
        return report

    try:
        cap = V4L2Capability()
        try:
            ioctl(fd, VIDIOC_QUERYCAP, cap)
        except OSError:
            return None
        caps = cap.device_caps if cap.capabilities & V4L2_CAP_DEVICE_CAPS else cap.capabilities
        if caps & V4L2_CAP_VIDEO_M2M_MPLANE:
            buf_type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE
        elif caps & V4L2_CAP_VIDEO_M2M:
            buf_type = V4L2_BUF_TYPE_VIDEO_OUTPUT
        else:
            return None  # camera, capture card, etc.

        stateful = False
        undisclosed: List[str] = []
        for index in range(256):
            desc = V4L2FmtDesc(index=index, type=buf_type)
            try:
                ioctl(fd, VIDIOC_ENUM_FMT, desc)
            except OSError:
                break
            fourcc = desc.pixelformat.to_bytes(4, "little").decode("latin-1")
            if fourcc not in V4L2_CODED_FORMATS:
                continue
            label, stateless, buckets, profile_ctrl = V4L2_CODED_FORMATS[fourcc]
            stateful = stateful or not stateless
            max_w, max_h = _v4l2_max_size(ioctl, fd, desc.pixelformat)

            names: List[str] = []
            found = set(buckets)
            if profile_ctrl:
                profiles = _v4l2_profiles(ioctl, fd, profile_ctrl[0])
                if profiles is None:
                    undisclosed.append(label)
                    for bucket in set(profile_ctrl[1].values()) - found:
                        report.summary.pop(bucket, None)  # unknown, not "no"
                else:
                    names = [name for _, name in profiles]
                    found |= {profile_ctrl[1][i] for i, _ in profiles if i in profile_ctrl[1]}
            for bucket in found:
                report.summary[bucket].update(max_w, max_h)
            report.profiles.append(
                ProfileEntry(name=label, raw_id=fourcc, formats=names, max_width=max_w, max_height=max_h)
            )
    finally:
        os.close(fd)

    if not report.profiles:
        return None  # encoder, scaler, JPEG block, etc.

    card = cap.card.decode("utf-8", errors="replace")
    drv = cap.driver.decode("utf-8", errors="replace")
    report.name = f"{card or sys_name} [{node}]"
    report.driver = f"{kdriver} / {drv}" if kdriver and kdriver != drv else drv
    if stateful:
        report.backend = "V4L2 mem2mem (stateful)"
        report.hwaccel_type = "v4l2m2m"
        report.hwaccel_device = node
    else:
        report.backend = "V4L2 mem2mem (stateless)"
        report.notes.append("Stateless decoder: standard ffmpeg builds can't use it, so it can't be benchmarked here.")
    report.notes.append("Max sizes are the driver's per-side limits, not a promise of smooth playback at that size.")
    if undisclosed:
        report.notes.append(f"Driver doesn't list profiles for {', '.join(undisclosed)}; 10-bit support is unknown.")
    return report


def _query_v4l2_decoders() -> List[GPUVideoReport]:
    nodes = sorted(glob.glob("/dev/video[0-9]*"), key=lambda n: int(re.sub(r"\D", "", n) or 0))
    return [rep for rep in map(_query_v4l2_decoder, nodes) if rep is not None]


def _query_vulkan_video_devices() -> Dict[str, Set[str]]:
    if not shutil.which("vulkaninfo"):
        return {}
    rc, out, _ = _run_cmd(["vulkaninfo"], timeout=10)
    if rc != 0:
        return {}

    result: Dict[str, Set[str]] = {}
    current_gpu: Optional[str] = None
    ext_pattern = re.compile(r"\b(VK_KHR_video_decode_(?:h264|h265|av1|vp9))\b")

    for line in out.splitlines():
        m_name = re.search(r"deviceName\s*=\s*(.+)", line)
        if m_name:
            current_gpu = m_name.group(1).strip()
            result.setdefault(current_gpu, set())
            continue
        if current_gpu:
            for ext in ext_pattern.findall(line):
                result[current_gpu].add(ext)
    return result


def query_linux_gpus() -> List[GPUVideoReport]:
    render_nodes = sorted(glob.glob("/dev/dri/renderD*"))
    nvdec_by_pci = _query_linux_nvdec()
    matched_nvdec_keys: Set[str] = set()
    vulkan_exts = _query_vulkan_video_devices()
    v4l2_reports = _query_v4l2_decoders()
    reports: List[GPUVideoReport] = []

    for node in render_nodes:
        friendly, vendor, pci_id, kdriver, pci_slot = _describe_linux_drm_node(node)

        if pci_slot and pci_slot in nvdec_by_pci:
            rep = nvdec_by_pci[pci_slot]
            rep.name = f"{rep.name} [{node}]"
            rep.device_id = f"{pci_id} ({pci_slot})"
            matched_nvdec_keys.add(pci_slot)
            for vk_gpu, exts in vulkan_exts.items():
                if exts and ("nvidia" in vk_gpu.lower() or rep.name.split("[")[0].strip().lower() in vk_gpu.lower()):
                    rep.notes.append(f"Vulkan Video Decode ({vk_gpu}): {', '.join(sorted(exts))}")
            reports.append(rep)
            continue

        report = GPUVideoReport(
            name=friendly,
            vendor=vendor,
            backend="VA-API (DRM)",
            device_id=pci_id,
            driver=kdriver,
            hwaccel_type="vaapi",
            hwaccel_device=node,
            summary=empty_summary(),
        )

        va_res = _query_vaapi_ctypes(node)
        if va_res is None:
            va_res = _query_vaapi_vainfo(node)

        if va_res is not None:
            va_driver, entries, summary = va_res
            report.driver = f"{kdriver} / {va_driver}" if kdriver else va_driver
            report.profiles = entries
            report.summary = summary
        else:
            report.hwaccel_type = ""
            if vendor == "NVIDIA" or kdriver == "nvidia":
                report.notes.append(
                    "Neither NVDEC (libcuda.so.1/libnvcuvid.so.1) nor VA-API could be opened on this NVIDIA node."
                )
            elif not pci_slot:
                report.notes.append(
                    "No VA-API driver for this device, which is normal on ARM boards. "
                    + ("Its video decoder is a separate V4L2 device, listed below." if v4l2_reports else
                       "No V4L2 video decoder (/dev/video*) was found either, so the kernel's video "
                       "decoder driver or its firmware may be missing.")
                )
            else:
                report.notes.append(
                    "Could not open VA-API on this node (ensure libva/libva-drm and the GPU's VA-API driver "
                    "e.g. intel-media-driver / mesa-va-drivers are installed, and you have permission on /dev/dri)."
                )

        for vk_gpu, exts in vulkan_exts.items():
            if exts and (vendor.lower() in vk_gpu.lower() or vk_gpu.lower() in friendly.lower()):
                report.notes.append(f"Vulkan Video Decode ({vk_gpu}): {', '.join(sorted(exts))}")

        reports.append(report)

    for key, nv_rep in nvdec_by_pci.items():
        if key not in matched_nvdec_keys:
            reports.append(nv_rep)

    reports.extend(v4l2_reports)

    if not reports:
        reports.append(
            GPUVideoReport(
                name="No Video Decode Devices Found",
                vendor="N/A",
                backend="Linux VA-API / NVDEC / V4L2",
                summary=empty_summary(),
                notes=["No /dev/dri/renderD*, CUDA/NVDEC or V4L2 decoder devices found (headless/container or no GPU driver loaded)."],
            )
        )

    return reports


# ---------------------------------------------------------------------------
# Optional Opt-In Benchmark Engine (requires `ffmpeg` in PATH)
# ---------------------------------------------------------------------------

# Bump when recipes or the source pattern change, so stale cached clips aren't reused.
CLIP_CACHE_VERSION = 2
CLIP_SECONDS = 4

# Per-bucket ffmpeg encoding recipes for cached synthetic clips: candidate
# (encoder_name, extra_args, use_vbv) tuples in priority order. If one encoder is
# missing or fails, the next is tried. Presets are chosen so the clips use the
# tools real video uses (CABAC, B-frames, deblocking, multiple references).
# use_vbv adds -maxrate/-bufsize; SVT-AV1 rejects those with a target bitrate.
SYNTH_ENCODER_RECIPES: Dict[str, List[Tuple[str, List[str], bool]]] = {
    "h264": [
        ("libx264", ["-pix_fmt", "yuv420p", "-profile:v", "high", "-preset", "veryfast", "-bf", "3", "-refs", "3", "-g", "60"], True),
    ],
    "h264_10": [
        ("libx264", ["-pix_fmt", "yuv420p10le", "-profile:v", "high10", "-preset", "veryfast", "-bf", "3", "-refs", "3", "-g", "60"], True),
    ],
    "hevc_8": [
        ("libx265", ["-pix_fmt", "yuv420p", "-preset", "superfast", "-g", "60", "-x265-params", "log-level=error"], True),
    ],
    "hevc_10": [
        ("libx265", ["-pix_fmt", "yuv420p10le", "-preset", "superfast", "-g", "60", "-x265-params", "log-level=error:profile=main10"], True),
    ],
    "vp8": [
        ("libvpx", ["-pix_fmt", "yuv420p", "-deadline", "realtime", "-cpu-used", "8", "-g", "60"], True),
    ],
    "vp9_8": [
        ("libvpx-vp9", ["-pix_fmt", "yuv420p", "-deadline", "realtime", "-cpu-used", "8", "-row-mt", "1", "-g", "60"], True),
    ],
    "vp9_10": [
        ("libvpx-vp9", ["-pix_fmt", "yuv420p10le", "-profile:v", "2", "-deadline", "realtime", "-cpu-used", "8", "-row-mt", "1", "-g", "60"], True),
    ],
    "av1_8_10": [
        ("libsvtav1", ["-pix_fmt", "yuv420p10le", "-preset", "10", "-g", "60"], False),
        ("librav1e", ["-pix_fmt", "yuv420p10le", "-speed", "10", "-g", "60"], False),
        ("libaom-av1", ["-pix_fmt", "yuv420p10le", "-cpu-used", "8", "-usage", "realtime", "-row-mt", "1", "-g", "60"], False),
    ],
    "mpeg2": [
        ("mpeg2video", ["-pix_fmt", "yuv420p", "-bf", "2", "-g", "15"], True),
    ],
}


def _default_cache_dir() -> Path:
    if platform.system() == "Windows":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home()))
        return base / "hw_av_caps" / "clips"
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else (Path.home() / ".cache")
    return base / "hw_av_caps" / "clips"


def _get_ffmpeg_encoders(ffmpeg_bin: str) -> Set[str]:
    rc, out, _ = _run_cmd([ffmpeg_bin, "-hide_banner", "-encoders"], timeout=10)
    if rc != 0:
        return set()
    encoders: Set[str] = set()
    for line in out.splitlines():
        m = re.match(r"^\s*[VAS\.][F\.][S\.][X\.][B\.][D\.]\s+(\S+)\s+", line)
        if m:
            encoders.add(m.group(1))
    return encoders


def _find_user_clip(clips_dir: Path, bucket: str, res_key: str) -> Optional[Path]:
    """Look for a user-supplied clip matching <bucket>_<res>.* or <bucket>.*."""
    for stem in (f"{bucket}_{res_key}", bucket):
        for ext in (".mkv", ".mp4", ".webm", ".ts", ".ivf"):
            cand = clips_dir / f"{stem}{ext}"
            if cand.is_file() and cand.stat().st_size > 0:
                return cand
    return None


def _ensure_benchmark_clip(
    ffmpeg_bin: str,
    available_encoders: Set[str],
    bucket: str,
    res_key: str,
    clips_dir: Optional[Path],
    cache_dir: Path,
    verbose_log: bool = False,
) -> Tuple[Optional[Path], str]:
    """Locate an existing clip or synthesize a cached test clip."""
    if clips_dir is not None:
        found = _find_user_clip(clips_dir, bucket, res_key)
        if found:
            return found, ""
        return None, f"no matching clip ({bucket}.mkv/mp4) in {clips_dir}"

    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = cache_dir / f"{bucket}_{res_key}_v{CLIP_CACHE_VERSION}.mkv"
    if cached.is_file() and cached.stat().st_size > 4096:
        return cached, ""

    recipes = SYNTH_ENCODER_RECIPES.get(bucket)
    if not recipes:
        return None, "no synthetic encoder recipe for this codec"

    candidates = [rec for rec in recipes if rec[0] in available_encoders]
    if not candidates:
        tried = ", ".join(rec[0] for rec in recipes)
        return None, f"ffmpeg missing encoder ({tried})"

    width, height, bitrate = BENCH_RESOLUTIONS[res_key]
    tmp_path = cache_dir / f".tmp_{bucket}_{res_key}_{os.getpid()}.mkv"
    errors: List[str] = []

    for enc_name, enc_args, use_vbv in candidates:
        if verbose_log:
            print(
                f"  [cache] Generating {CLIP_SECONDS}s {res_key} {bucket} test clip with {enc_name}...",
                file=sys.stderr,
            )
        # Moving test pattern + temporal noise so the encoder has real work to code
        cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel", "error",
            "-f", "lavfi",
            "-i", f"testsrc2=size={width}x{height}:rate=30:duration={CLIP_SECONDS}",
            "-vf", "noise=alls=12:allf=t",
            "-c:v", enc_name,
            *enc_args,
            "-b:v", bitrate,
        ]
        if use_vbv:
            cmd += ["-maxrate", bitrate, "-bufsize", bitrate]
        cmd += ["-an", str(tmp_path)]

        try:
            rc, _, err = _run_cmd(cmd, timeout=600)
            if rc == 0 and tmp_path.is_file() and tmp_path.stat().st_size > 4096:
                tmp_path.replace(cached)
                return cached, ""
        finally:
            tmp_path.unlink(missing_ok=True)
        errors.append(f"{enc_name}: {_pick_ffmpeg_error(err, rc)}")

    return None, f"clip generation failed ({'; '.join(errors)})"


def _pick_ffmpeg_error(err: str, rc: int) -> str:
    """Pick the most informative stderr line (ffmpeg's last line is often generic)."""
    lines = [ln.strip() for ln in err.splitlines() if ln.strip()]
    for ln in lines:
        if re.search(r"error|fail|invalid|unsupported|not support|no such|cannot|timed out", ln, re.I):
            return ln[:120]
    return lines[-1][:120] if lines else f"ffmpeg exit {rc}"


# Pixel format of decoded frames when they really are on the GPU
HWACCEL_PIX_FMTS = {"d3d11va": {"d3d11"}, "vaapi": {"vaapi"}, "cuda": {"cuda"}}

# ffmpeg codec names expected in a clip for each bucket prefix (h264_10 -> h264, ...)
CLIP_CODECS = {
    "h264": {"h264"}, "hevc": {"hevc"}, "vp8": {"vp8"}, "vp9": {"vp9"}, "av1": {"av1"},
    "mpeg2": {"mpeg2video"}, "vc1": {"vc1", "wmv3"},
}

# ffmpeg's V4L2 mem2mem decoders by bucket prefix (there is none for AV1)
V4L2M2M_DECODERS = {p: f"{p}_v4l2m2m" for p in ("h264", "hevc", "vp8", "vp9", "mpeg2", "vc1")}

BENCH_SHORT_FRAMES = 60       # baseline run that captures ffmpeg/driver startup cost
BENCH_MAX_FRAMES = 200_000


def _build_hwaccel_decode_cmd(
    ffmpeg_bin: str,
    hwaccel_type: str,
    hwaccel_device: str,
    decoder: str,
    frames: int,
) -> List[str]:
    """Build an ffmpeg command pinned to a specific GPU, keeping decoded frames on GPU.

    Reads the looped clip from stdin; see _timed_decode.
    """
    # "info" level is required: the output pixel format and frame count are read from the log
    cmd = [ffmpeg_bin, "-hide_banner", "-nostdin", "-nostats", "-loglevel", "info"]

    if hwaccel_type == "d3d11va":
        cmd += [
            "-init_hw_device", f"d3d11va=dev:{hwaccel_device}",
            "-hwaccel", "d3d11va",
            "-hwaccel_device", "dev",
            "-hwaccel_output_format", "d3d11",
        ]
    elif hwaccel_type == "vaapi":
        cmd += [
            "-init_hw_device", f"vaapi=dev:{hwaccel_device}",
            "-hwaccel", "vaapi",
            "-hwaccel_device", "dev",
            "-hwaccel_output_format", "vaapi",
        ]
    elif hwaccel_type == "cuda":
        cmd += [
            "-init_hw_device", f"cuda=dev:{hwaccel_device}",
            "-hwaccel", "cuda",
            "-hwaccel_device", "dev",
            "-hwaccel_output_format", "cuda",
        ]
    elif hwaccel_type == "v4l2m2m":
        # A named decoder, not a hwaccel: it fails rather than falling back to the CPU.
        # ffmpeg picks the /dev/video* node itself; _timed_decode checks which one it used.
        cmd += ["-c:v", decoder]
    else:
        raise ValueError(f"Unsupported hwaccel_type: {hwaccel_type}")

    cmd += [
        "-f", "matroska", "-i", "pipe:0",
        "-map", "0:v:0",
        "-frames:v", str(frames),
        "-f", "null", "-",
    ]
    return cmd


def _parse_frame_count(err: str) -> int:
    matches = re.findall(r"frame=\s*(\d+)", err)
    return int(matches[-1]) if matches else 0


def _probe_clip(ffmpeg_bin: str, clip_path: Path) -> Tuple[float, str, str, str]:
    """Return (average video bits per frame, codec name, 'WxH', error) without decoding.

    Only the video stream is counted, over at most the first 1800 frames.
    """
    # framecrc writes one "stream, dts, pts, duration, size, crc" line per packet
    rc, out, err = _run_cmd(
        [ffmpeg_bin, "-hide_banner", "-nostdin", "-nostats", "-loglevel", "info",
         "-i", str(clip_path), "-map", "0:v:0", "-c", "copy", "-frames:v", "1800", "-f", "framecrc", "-"],
        timeout=60,
    )
    if rc != 0:
        return 0.0, "", "", f"could not read clip ({_pick_ffmpeg_error(err, rc)})"
    sizes = [int(m) for m in re.findall(r"^0,\s*-?\d+,\s*-?\d+,\s*-?\d+,\s*(\d+),", out, re.M)]
    if not sizes:
        return 0.0, "", "", "clip has no readable video frames"
    codec = re.search(r"Video:\s*(\w+)", err)
    dims = re.search(r"Video:.*?\b(\d{2,5}x\d{2,5})\b", err)
    return sum(sizes) * 8 / len(sizes), codec.group(1) if codec else "", dims.group(1) if dims else "", ""


def _timed_decode(
    ffmpeg_bin: str,
    hwaccel_type: str,
    hwaccel_device: str,
    decoder: str,
    clip_path: Path,
    frames: int,
    timeout: int,
) -> Tuple[int, float, str]:
    """Decode `frames` frames; return (frames decoded, wall seconds, error).

    ffmpeg exits 0 even when the GPU rejects a stream and it falls back to the CPU,
    so success additionally requires that the output frames are GPU surfaces.

    A second ffmpeg process loops the compressed clip into the decoder through a pipe.
    Looping inside the decoding process seeks, which makes ffmpeg re-create the H.264
    GPU decoder each time (slow, and fatal with GPU frames on some versions).
    """
    cmd = _build_hwaccel_decode_cmd(ffmpeg_bin, hwaccel_type, hwaccel_device, decoder, frames)
    # Finite, so a decoder that errors on every frame ends instead of waiting forever;
    # the margin covers packets held back for reordering or not shown.
    feed_frames = frames + max(300, frames // 4)
    feed_cmd = [
        ffmpeg_bin, "-hide_banner", "-nostdin", "-loglevel", "error",
        "-stream_loop", "-1", "-i", str(clip_path),
        "-map", "0:v:0", "-c", "copy", "-frames:v", str(feed_frames), "-f", "matroska", "pipe:1",
    ]
    t0 = time.perf_counter()
    try:
        feeder = subprocess.Popen(
            feed_cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        )
    except OSError as exc:
        return 0, 0.0, f"could not start ffmpeg ({exc})"
    try:
        rc, _, err = _run_cmd(cmd, timeout=timeout, stdin=feeder.stdout)
        elapsed = time.perf_counter() - t0
    finally:
        feeder.kill()
        if feeder.stdout:
            feeder.stdout.close()
        feeder.wait()

    # Checked before rc: a fallback can also surface as a filter/encoder failure
    if re.search(r"Failed setup for format|hwaccel initialisation returned error", err):
        reason = re.search(r"\]\s*(.*(?:lacking|not support|unsupported|exceed).*)", err, re.I)
        detail = f": {reason.group(1).strip()[:90]}" if reason else ""
        return 0, elapsed, f"GPU rejected this clip, ffmpeg fell back to CPU{detail}"
    if rc != 0:
        if hwaccel_type == "v4l2m2m" and err.startswith("timed out"):
            return 0, elapsed, "ffmpeg hung on the V4L2 decoder; try mpv --hwdec=v4l2m2m-copy instead"
        return 0, elapsed, f"decode failed ({_pick_ffmpeg_error(err, rc)})"

    out_fmt = re.search(r"Video:\s*wrapped_avframe[^,]*,\s*(\w+)", err)
    if hwaccel_type == "v4l2m2m":
        if f"({decoder})" not in err:
            return 0, elapsed, "could not confirm that the V4L2 decoder was used"
        used = re.search(r"Using device (/dev/\S+)", err)
        if used and used.group(1) != hwaccel_device:
            return 0, elapsed, f"ffmpeg used {used.group(1)} instead of {hwaccel_device}"
    elif not out_fmt:
        return 0, elapsed, "could not confirm that decoding ran on the GPU"
    elif out_fmt.group(1) not in HWACCEL_PIX_FMTS[hwaccel_type]:
        return 0, elapsed, f"ffmpeg decoded on the CPU (output was {out_fmt.group(1)})"

    decoded = _parse_frame_count(err)
    if decoded < frames * 0.95:
        return decoded, elapsed, f"only {decoded} of {frames} frames decoded"
    return decoded, elapsed, ""


def _benchmark_single_decode(
    ffmpeg_bin: str,
    hwaccel_type: str,
    hwaccel_device: str,
    clip_path: Path,
    bucket: str,
    target_seconds: float = 5.0,
) -> Tuple[Optional[float], Optional[float], str, str]:
    """Measure sustained GPU decode speed; return (fps, mbps, 'WxH', error_note).

    Startup cost (process launch, driver init, first frames) is cancelled out by
    timing a short and a long run and dividing the extra frames by the extra time.
    """
    bits_per_frame, codec, dims, err = _probe_clip(ffmpeg_bin, clip_path)
    if err:
        return None, None, dims, err
    if codec not in CLIP_CODECS[bucket.split("_")[0]]:
        return None, None, dims, f"{clip_path.name} contains {codec or 'unknown'} video"

    decoder = ""
    if hwaccel_type == "v4l2m2m":
        decoder = V4L2M2M_DECODERS.get(bucket.split("_")[0], "")
        if not decoder:
            return None, None, dims, "ffmpeg has no V4L2 decoder for this codec"

    def run(frames: int, timeout: int) -> Tuple[int, float, str]:
        return _timed_decode(ffmpeg_bin, hwaccel_type, hwaccel_device, decoder, clip_path, frames, timeout)

    # First run warms the driver and file cache; keep the faster of the two
    shorts: List[Tuple[int, float]] = []
    for _ in range(2):
        n, t, err = run(BENCH_SHORT_FRAMES, 30 if decoder else 90)
        if err:
            return None, None, dims, err
        shorts.append((n, t))
    n_short, t_short = min(shorts, key=lambda x: x[1])

    # The short run underestimates fast GPUs, so grow the long run until it is long enough
    long_timeout = int(90 + target_seconds * 6)
    fps_est = n_short / t_short
    fps = 0.0
    for _ in range(4):
        extra = max(BENCH_SHORT_FRAMES, math.ceil(fps_est * target_seconds))
        n_long, t_long, err = run(min(n_short + extra, BENCH_MAX_FRAMES), long_timeout)
        if err:
            return None, None, dims, err
        d_frames, d_time = n_long - n_short, t_long - t_short
        if d_frames <= 0 or d_time <= 0.01:
            fps_est *= 8
            continue
        fps = d_frames / d_time
        if d_time >= target_seconds * 0.7 or n_long >= BENCH_MAX_FRAMES:
            break
        fps_est = min(fps, fps_est * 20)

    if fps <= 0:
        return None, None, dims, "decode was too fast to time reliably"
    return round(fps, 1), round(fps * bits_per_frame / 1_000_000.0, 1), dims, ""


def run_benchmarks(
    reports: List[GPUVideoReport],
    res_key: str,
    codec_filter: Optional[Set[str]],
    clips_dir: Optional[Path],
    target_seconds: float,
    quiet: bool = False,
) -> None:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        for rep in reports:
            rep.notes.append("Benchmark skipped: `ffmpeg` not found in PATH.")
        return

    available_encoders = _get_ffmpeg_encoders(ffmpeg_bin)
    cache_dir = _default_cache_dir()

    for rep in reports:
        if not rep.hwaccel_type or not rep.profiles:
            continue

        if not quiet:
            print(f"[benchmark] Testing {rep.name} ({rep.hwaccel_type}:{rep.hwaccel_device})...", file=sys.stderr)

        if codec_filter:
            skipped = [k for _, k in SUMMARY_BUCKETS
                       if k in codec_filter and not (k in rep.summary and rep.summary[k].supported)]
            if skipped:
                rep.notes.append(f"Not benchmarked (not reported as supported): {', '.join(skipped)}")

        for _, bucket in SUMMARY_BUCKETS:
            st = rep.summary.get(bucket)
            if not st or not st.supported:
                continue
            if codec_filter and bucket not in codec_filter:
                continue

            # Downshift 4k benchmark to 1080p if GPU reports a lower max resolution
            effective_res = res_key
            if res_key == "4k" and st.max_width > 0 and st.max_width < 3840:
                effective_res = "1080p"

            clip_path, clip_err = _ensure_benchmark_clip(
                ffmpeg_bin=ffmpeg_bin,
                available_encoders=available_encoders,
                bucket=bucket,
                res_key=effective_res,
                clips_dir=clips_dir,
                cache_dir=cache_dir,
                verbose_log=not quiet,
            )
            if not clip_path:
                st.bench_note = clip_err
                continue

            fps, mbps, dims, dec_err = _benchmark_single_decode(
                ffmpeg_bin=ffmpeg_bin,
                hwaccel_type=rep.hwaccel_type,
                hwaccel_device=rep.hwaccel_device,
                clip_path=clip_path,
                bucket=bucket,
                target_seconds=target_seconds,
            )
            # User clips can be any size, so label them with their real dimensions
            st.bench_resolution = dims if clips_dir is not None else effective_res
            if dec_err:
                st.bench_note = dec_err
            else:
                st.bench_fps = fps
                st.bench_mbps = mbps


# ---------------------------------------------------------------------------
# Output Formatting & CLI
# ---------------------------------------------------------------------------

def render_text(reports: List[GPUVideoReport], verbose: bool = False) -> str:
    lines: List[str] = []
    lines.append(f"Hardware Video Decode Capabilities ({platform.system()} {platform.release()})")
    lines.append("=" * 72)

    for idx, rep in enumerate(reports, start=1):
        sw_tag = " [Software]" if rep.is_software else ""
        lines.append(f"\n[{idx}] {rep.name}{sw_tag}")
        lines.append(f"    Vendor  : {rep.vendor} ({rep.device_id})")
        lines.append(f"    Backend : {rep.backend}")
        if rep.driver:
            lines.append(f"    Driver  : {rep.driver}")

        if rep.profiles:
            lines.append("    Decode Support:")
            for label, key in SUMMARY_BUCKETS:
                st = rep.summary.get(key)
                if st is None:
                    status = "n/a  (not reported)"
                elif st.supported:
                    details: List[str] = []
                    res = format_resolution_label(st.max_width, st.max_height)
                    if res:
                        details.append(f"up to {res}")
                    if st.bench_fps is not None and st.bench_mbps is not None:
                        details.append(f"bench {st.bench_resolution}: ~{st.bench_fps:.0f} fps, ~{st.bench_mbps:.0f} Mbps")
                    elif st.bench_note:
                        details.append(f"no bench result: {st.bench_note}")
                    status = f"YES  ({' | '.join(details)})" if details else "YES"
                else:
                    status = "no"
                lines.append(f"      {label:<22} : {status}")
        else:
            lines.append("    Decode Support: (no hardware decode profiles reported)")

        if verbose and rep.profiles:
            lines.append("    Raw Profiles:")
            for p in rep.profiles:
                extras: List[str] = []
                if p.max_width and p.max_height:
                    extras.append(f"max {format_resolution_label(p.max_width, p.max_height)}")
                if p.formats:
                    extras.append(", ".join(p.formats))
                suffix = f" [{' | '.join(extras)}]" if extras else ""
                lines.append(f"      - {p.name}{suffix}")

        for note in rep.notes:
            lines.append(f"    Note: {note}")

    return "\n".join(lines)


def _parse_codec_filter(text: str) -> Set[str]:
    """Expand --bench-codecs into bucket keys, rejecting names that match nothing."""
    valid = {key for _, key in SUMMARY_BUCKETS}
    result: Set[str] = set()
    for name in (part.strip().lower() for part in text.split(",")):
        if not name:
            continue
        if name in valid:
            result.add(name)
        elif name in CODEC_FAMILIES:
            result.update(CODEC_FAMILIES[name])
        else:
            raise argparse.ArgumentTypeError(
                f"unknown codec '{name}'. Use: {', '.join(k for _, k in SUMMARY_BUCKETS)}"
                f" (or a family: {', '.join(CODEC_FAMILIES)})"
            )
    return result


def _parse_seconds(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = 0.0
    if not 1 <= value <= 120:
        raise argparse.ArgumentTypeError("must be a number from 1 to 120")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Report hardware AV decode (playback) capabilities, max resolutions, and optional benchmarks per GPU or decoder."
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Show all raw decoder profiles, GUIDs, pixel formats, and resolutions."
    )
    parser.add_argument("--json", action="store_true", help="Output structured JSON.")
    parser.add_argument(
        "--include-software",
        action="store_true",
        help="(Windows) Include software adapters such as Microsoft Basic Render Driver.",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run opt-in ffmpeg hardware decode throughput benchmarks (FPS & Mbps) per supported codec.",
    )
    parser.add_argument(
        "--bench-res",
        choices=["1080p", "4k"],
        default="1080p",
        help="Resolution for synthetic benchmark clips (default: 1080p; use 4k for heavier stress tests).",
    )
    parser.add_argument(
        "--bench-codecs",
        type=_parse_codec_filter,
        default=None,
        help="Comma-separated codecs to benchmark: exact keys (h264,hevc_10,av1_8_10) or families "
             "(avc,hevc,vp9,av1). Defaults to all supported.",
    )
    parser.add_argument(
        "--bench-seconds",
        type=_parse_seconds,
        default=5.0,
        help="Approximate measured decode time per codec, 1-120 (default: 5). Longer is steadier.",
    )
    parser.add_argument(
        "--clips-dir",
        type=Path,
        default=None,
        help="Optional directory of pre-encoded test clips (<codec>.mkv/mp4) to use instead of cached synthesis.",
    )
    args = parser.parse_args()

    system = platform.system()
    if system == "Windows":
        reports = query_windows_gpus(include_software=args.include_software)
    elif system == "Linux":
        reports = query_linux_gpus()
    else:
        print(f"Unsupported OS: {system}. This script supports Windows and Linux.", file=sys.stderr)
        return 1

    if args.benchmark:
        run_benchmarks(
            reports=reports,
            res_key=args.bench_res,
            codec_filter=args.bench_codecs,
            clips_dir=args.clips_dir,
            target_seconds=args.bench_seconds,
            quiet=args.json,
        )

    if args.json:
        print(json.dumps([asdict(r) for r in reports], indent=2))
    else:
        print(render_text(reports, verbose=args.verbose))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())