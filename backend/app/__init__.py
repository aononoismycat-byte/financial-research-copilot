"""Financial Research Copilot backend."""

import os as _os
import sys as _sys

__version__ = "0.2.0"

if _sys.platform == "win32":  # pragma: no cover - platform specific
    # Interpreters that bundle an old msvcp140.dll next to python.exe (e.g.
    # Anaconda) make recent onnxruntime wheels crash with an access violation.
    # Loading the system C++ runtime *before* any native extension (PyMuPDF,
    # onnxruntime) pins the newer DLL for the whole process.
    import ctypes as _ctypes

    _dll = _os.path.join(_os.environ.get("SystemRoot", r"C:\Windows"), "System32", "msvcp140.dll")
    if _os.path.exists(_dll):
        try:
            _ctypes.WinDLL(_dll)
        except OSError:
            pass
