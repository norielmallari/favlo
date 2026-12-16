"""Decode one still into uint8 RGB or RGBA.

A PNG is read by the vendored decoder, including gray, palette, low bit
depth, 16-bit, and interlaced files. Any other still uses the platform
bitmap decoder. The alpha plane is kept when the file has one. A tower that
wants only color calls ``as_rgb``.
"""

from __future__ import annotations

import os

import numpy as np

_PNG = b"\x89PNG\r\n\x1a\n"


def decode_still(blob: bytes) -> np.ndarray:
    """``(height, width, 3)`` or ``(height, width, 4)``, uint8."""
    if blob.startswith(_PNG):
        return _png(blob)
    if os.name == "nt":
        return _windows(blob)
    return _apple(blob)


def as_rgb(image: np.ndarray) -> np.ndarray:
    """Color planes. An alpha channel is dropped, not composited."""
    if image.ndim != 3 or image.dtype != np.uint8 or image.shape[2] not in (3, 4):
        message = f"image is {getattr(image, 'shape', None)} {getattr(image, 'dtype', None)}"
        raise RuntimeError(message)
    if image.shape[2] == 4:
        return np.ascontiguousarray(image[:, :, :3])
    return np.ascontiguousarray(image)


def _png(blob: bytes) -> np.ndarray:
    from favlo.png import Error, Reader

    try:
        width, height, rows, info = Reader(bytes=blob).asDirect()
    except Error as exc:
        message = "image format is unsupported"
        raise RuntimeError(message) from exc
    bitdepth = int(info["bitdepth"])
    planes = int(info["planes"])
    scale = 255.0 / float((1 << bitdepth) - 1)
    stacked = []
    for row in rows:
        sample = np.asarray(row)
        if bitdepth > 8:
            sample = np.rint(sample.astype(np.float32) * scale).astype(np.uint8)
        else:
            sample = sample.astype(np.uint8, copy=False)
        stacked.append(sample.reshape(width, planes))
    image = np.stack(stacked, axis=0)
    if info.get("greyscale"):
        gray = image[:, :, :1]
        if info.get("alpha"):
            image = np.concatenate([np.repeat(gray, 3, axis=2), image[:, :, 1:2]], axis=2)
        else:
            image = np.repeat(gray, 3, axis=2)
    return np.ascontiguousarray(image)


def _apple(blob: bytes) -> np.ndarray:
    from AppKit import NSBitmapImageRep
    from Foundation import NSData

    data = NSData.dataWithBytes_length_(blob, len(blob))
    rep = NSBitmapImageRep.imageRepWithData_(data)
    if rep is None:
        message = "image format is unsupported"
        raise RuntimeError(message)
    width = int(rep.pixelsWide())
    height = int(rep.pixelsHigh())
    planes = int(rep.samplesPerPixel())
    depth = int(rep.bitsPerSample())
    pixel = int(rep.bitsPerPixel()) // 8
    row_bytes = int(rep.bytesPerRow())
    if (
        width < 1
        or height < 1
        or planes < 1
        or depth not in (8, 16)
        or pixel < 1
        or bool(rep.isPlanar())
        or row_bytes < width * pixel
    ):
        message = "image format is unsupported"
        raise RuntimeError(message)
    raw = np.frombuffer(rep.bitmapData(), dtype=np.uint8, count=row_bytes * height).copy()
    if depth == 16:
        samples = np.frombuffer(raw.tobytes(), dtype="<u2").reshape(height, row_bytes // 2)
        samples = samples[:, : width * (pixel // 2)].reshape(height, width, pixel // 2)
        samples = np.rint(samples.astype(np.float32) * (255.0 / 65535.0)).astype(np.uint8)
        planes = min(planes, samples.shape[2])
        samples = samples[:, :, :planes]
    else:
        samples = raw.reshape(height, row_bytes)[:, : width * pixel].reshape(height, width, pixel)
        samples = samples[:, :, :planes]
    return _channels(samples, alpha=bool(rep.hasAlpha()))


def _channels(samples: np.ndarray, *, alpha: bool) -> np.ndarray:
    planes = int(samples.shape[2])
    if planes == 1:
        return np.repeat(samples, 3, axis=2)
    if planes == 2:
        gray = np.repeat(samples[:, :, :1], 3, axis=2)
        return np.ascontiguousarray(np.concatenate([gray, samples[:, :, 1:2]], axis=2))
    if planes >= 4 or (planes == 3 and alpha):
        return np.ascontiguousarray(samples[:, :, :4] if planes >= 4 else samples)
    return np.ascontiguousarray(samples[:, :, :3])


def _windows(blob: bytes) -> np.ndarray:
    import ctypes

    if not blob:
        message = "image format is unsupported"
        raise RuntimeError(message)
    _gdiplus()
    gdi = ctypes.WinDLL("gdiplus")
    ole = ctypes.WinDLL("ole32")
    kernel = ctypes.WinDLL("kernel32")
    kernel.GlobalAlloc.restype = ctypes.c_void_p
    kernel.GlobalLock.restype = ctypes.c_void_p
    kernel.GlobalAlloc.argtypes = [ctypes.c_uint, ctypes.c_size_t]
    kernel.GlobalLock.argtypes = [ctypes.c_void_p]
    kernel.GlobalUnlock.argtypes = [ctypes.c_void_p]
    kernel.GlobalFree.argtypes = [ctypes.c_void_p]
    ole.CreateStreamOnHGlobal.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    ole.CreateStreamOnHGlobal.restype = ctypes.c_long
    gdi.GdipCreateBitmapFromStream.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    gdi.GdipCreateBitmapFromStream.restype = ctypes.c_int
    gdi.GdipGetImageWidth.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]
    gdi.GdipGetImageHeight.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]
    gdi.GdipDisposeImage.argtypes = [ctypes.c_void_p]
    gdi.GdipDisposeImage.restype = ctypes.c_int
    handle = kernel.GlobalAlloc(0x0002, len(blob))
    if not handle:
        message = "image format is unsupported"
        raise RuntimeError(message)
    locked = kernel.GlobalLock(handle)
    ctypes.memmove(locked, blob, len(blob))
    kernel.GlobalUnlock(handle)
    stream = ctypes.c_void_p()
    if ole.CreateStreamOnHGlobal(handle, True, ctypes.byref(stream)) != 0 or not stream:
        kernel.GlobalFree(handle)
        message = "image format is unsupported"
        raise RuntimeError(message)
    bitmap = ctypes.c_void_p()
    try:
        if gdi.GdipCreateBitmapFromStream(stream, ctypes.byref(bitmap)) != 0 or not bitmap:
            message = "image format is unsupported"
            raise RuntimeError(message)
        width = ctypes.c_uint()
        height = ctypes.c_uint()
        gdi.GdipGetImageWidth(bitmap, ctypes.byref(width))
        gdi.GdipGetImageHeight(bitmap, ctypes.byref(height))
        wide = int(width.value)
        high = int(height.value)
        if wide < 1 or high < 1:
            message = "image format is unsupported"
            raise RuntimeError(message)

        class _Rect(ctypes.Structure):
            _fields_ = (
                ("X", ctypes.c_int),
                ("Y", ctypes.c_int),
                ("Width", ctypes.c_int),
                ("Height", ctypes.c_int),
            )

        class _Data(ctypes.Structure):
            _fields_ = (
                ("Width", ctypes.c_uint),
                ("Height", ctypes.c_uint),
                ("Stride", ctypes.c_int),
                ("PixelFormat", ctypes.c_int),
                ("Scan0", ctypes.c_void_p),
                ("Reserved", ctypes.c_size_t),
            )

        data = _Data()
        rect = _Rect(0, 0, wide, high)
        gdi.GdipBitmapLockBits.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_Rect),
            ctypes.c_uint,
            ctypes.c_int,
            ctypes.POINTER(_Data),
        ]
        gdi.GdipBitmapLockBits.restype = ctypes.c_int
        gdi.GdipBitmapUnlockBits.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Data)]
        gdi.GdipBitmapUnlockBits.restype = ctypes.c_int
        if gdi.GdipBitmapLockBits(bitmap, ctypes.byref(rect), 1, 0x00021808, ctypes.byref(data)) != 0:
            message = "image format is unsupported"
            raise RuntimeError(message)
        try:
            step = int(data.Stride)
            raw = (ctypes.c_ubyte * (abs(step) * high))()
            ctypes.memmove(raw, data.Scan0, abs(step) * high)
        finally:
            gdi.GdipBitmapUnlockBits(bitmap, ctypes.byref(data))
        view = np.frombuffer(raw, dtype=np.uint8).reshape(high, abs(step))
        if step < 0:
            view = view[::-1]
        return np.ascontiguousarray(view[:, : wide * 3].reshape(high, wide, 3)[:, :, ::-1])
    finally:
        if bitmap:
            gdi.GdipDisposeImage(bitmap)
        _release(stream)


_GDIPLUS: int | None = None


def _gdiplus() -> None:
    import ctypes

    global _GDIPLUS
    if _GDIPLUS is not None:
        return
    token = ctypes.c_ulong()

    class _Input(ctypes.Structure):
        _fields_ = (
            ("GdiplusVersion", ctypes.c_uint32),
            ("DebugEventCallback", ctypes.c_void_p),
            ("SuppressBackgroundThread", ctypes.c_int),
            ("SuppressExternalCodecs", ctypes.c_int),
        )

    status = ctypes.WinDLL("gdiplus").GdiplusStartup(
        ctypes.byref(token), ctypes.byref(_Input(1, None, 0, 0)), None
    )
    if status != 0:
        message = "image format is unsupported"
        raise RuntimeError(message)
    _GDIPLUS = int(token.value)


def _release(unknown: object) -> None:
    import ctypes

    table = ctypes.cast(unknown, ctypes.POINTER(ctypes.c_void_p))
    function = ctypes.cast(
        ctypes.cast(table[0], ctypes.POINTER(ctypes.c_void_p))[2],
        ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p),
    )
    function(unknown)
