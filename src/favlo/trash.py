"""Move a path into the system Trash instead of unlinking it."""

from __future__ import annotations

import os
from pathlib import Path


def trash_path(path: Path) -> None:
    """Put ``path`` in Trash. A missing path is a no-op."""
    if not path.exists():
        return
    if os.name == "nt":
        _windows(path)
        return
    from Foundation import NSURL, NSFileManager

    url = NSURL.fileURLWithPath_(str(path.resolve()))
    ok, _result, error = NSFileManager.defaultManager().trashItemAtURL_resultingItemURL_error_(
        url, None, None
    )
    if ok:
        return
    message = "trash failed"
    if error is not None:
        detail = str(error)
        if detail:
            message = f"trash failed: {detail}"
    raise OSError(message)


def _windows(path: Path) -> None:
    import ctypes
    from ctypes import wintypes

    class SHFILEOPSTRUCTW(ctypes.Structure):
        _fields_ = (
            ("hwnd", wintypes.HWND),
            ("wFunc", wintypes.UINT),
            ("pFrom", wintypes.LPCWSTR),
            ("pTo", wintypes.LPCWSTR),
            ("fFlags", wintypes.WORD),
            ("fAnyOperationsAborted", wintypes.BOOL),
            ("hNameMappings", wintypes.LPVOID),
            ("lpszProgressTitle", wintypes.LPCWSTR),
        )

    source = ctypes.create_unicode_buffer(str(path.resolve()) + "\0")
    op = SHFILEOPSTRUCTW()
    op.wFunc = 3
    op.pFrom = ctypes.cast(source, wintypes.LPCWSTR)
    op.fFlags = 0x0004 | 0x0010 | 0x0040 | 0x0400
    shell32 = ctypes.WinDLL("shell32", use_last_error=True)
    shell32.SHFileOperationW.argtypes = [ctypes.POINTER(SHFILEOPSTRUCTW)]
    shell32.SHFileOperationW.restype = ctypes.c_int
    status = int(shell32.SHFileOperationW(ctypes.byref(op)))
    if status != 0 or op.fAnyOperationsAborted or path.exists():
        message = "trash failed"
        raise OSError(message)
