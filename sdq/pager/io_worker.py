from __future__ import annotations

import ctypes
import fcntl
import mmap
import os
import sys
import threading


DEFAULT_ALIGNMENT = 4096


def aligned_window(offset: int, nbytes: int, alignment: int = DEFAULT_ALIGNMENT):
    """Return (start, length, inner_offset) covering [offset, offset+nbytes).

    Direct I/O requires the file offset, the transfer length, and the user
    buffer address all be aligned to the device logical block size. Experts
    are not guaranteed to be block-aligned in every config, so reads are
    widened to the enclosing aligned window and the payload is sliced out.
    """
    if nbytes <= 0:
        raise ValueError("nbytes must be positive")
    if alignment <= 0:
        raise ValueError("alignment must be positive")
    start = (int(offset) // alignment) * alignment
    end = -(-(int(offset) + int(nbytes)) // alignment) * alignment
    return start, end - start, int(offset) - start


class StoreIO:
    """Positional reads from the packed expert file with real direct I/O.

    Modes, selected at open time:
      - ``o_direct``  Linux: O_DIRECT fd + libc pread into a page-aligned
        anonymous mmap buffer. Payload windows are widened to 4096-byte
        boundaries; ``os.preadv`` is not required (absent on Python 3.8).
      - ``nocache``   macOS: F_NOCACHE disables the unified buffer cache; a
        normal pread then bypasses caching without alignment constraints.
      - ``buffered``  plain pread. Used when the platform lacks direct I/O,
        when the open fails, or when the caller did not request it.

    Every downgrade from a requested direct mode is recorded in ``fallbacks``
    and surfaced in ``stats()`` so measurements can state which path ran.
    ``bytes_read`` counts payload bytes (what the pager asked for);
    ``device_bytes_read`` counts the bytes actually transferred, which is
    larger for o_direct because of window padding.
    """

    def __init__(self, path, direct: bool = False,
                 alignment: int = DEFAULT_ALIGNMENT):
        self.path = str(path)
        self.direct_requested = bool(direct)
        self.alignment = int(alignment)
        self.mode = "buffered"
        self.fallbacks = []
        self.bytes_read = 0
        self.device_bytes_read = 0
        self.fd = None
        self._pread = None
        self._tls = None
        self._lock = threading.Lock()
        self._open()

    # -- open -------------------------------------------------------------
    def _open(self) -> None:
        if self.direct_requested and sys.platform.startswith("linux") \
                and hasattr(os, "O_DIRECT"):
            try:
                fd = os.open(self.path, os.O_RDONLY | os.O_DIRECT)
            except OSError as exc:
                self.fallbacks.append(
                    "O_DIRECT open failed (%s); using buffered I/O"
                    % (exc.strerror or exc))
            else:
                pread = self._load_pread(fd)
                if pread is not None:
                    reason = self._probe_direct(fd, pread)
                    if reason is None:
                        self.fd = fd
                        self._pread = pread
                        self.mode = "o_direct"
                        return
                    self.fallbacks.append(reason)
                    buf = getattr(self._tls, "buf", None)
                    if buf is not None:
                        buf.close()
                    self._tls = None
                    self._pread = None
                    os.close(fd)
        elif self.direct_requested and sys.platform != "darwin":
            self.fallbacks.append(
                "direct I/O unsupported on %s without O_DIRECT; "
                "using buffered I/O" % sys.platform)

        self.fd = os.open(self.path, os.O_RDONLY)
        if self.direct_requested and sys.platform == "darwin":
            try:
                fcntl.fcntl(self.fd, getattr(fcntl, "F_NOCACHE", 48), 1)
            except OSError as exc:
                self.fallbacks.append(
                    "F_NOCACHE failed (%s); using buffered I/O"
                    % (exc.strerror or exc))
            else:
                self.mode = "nocache"

    def _load_pread(self, fd):
        try:
            libc = ctypes.CDLL(None, use_errno=True)
            pread = libc.pread
            pread.restype = ctypes.c_ssize_t
            pread.argtypes = [
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_longlong,
            ]
        except (OSError, AttributeError) as exc:
            os.close(fd)
            self.fallbacks.append(
                "libc pread unavailable (%s); using buffered I/O" % (exc,))
            return None
        return pread

    def _probe_direct(self, fd, pread):
        """Validate O_DIRECT end to end before committing to it.

        O_DIRECT open can succeed on a filesystem that rejects aligned reads
        (e.g. tmpfs), which would otherwise fail mid-run. One aligned probe
        read at offset 0 converts that into an open-time, recorded fallback.
        Returns None on success or a fallback reason string.
        """
        size = os.fstat(fd).st_size
        if size < self.alignment:
            return ("file is %d B, smaller than the %d B direct-I/O alignment; "
                    "using buffered I/O" % (size, self.alignment))
        self._tls = threading.local()
        try:
            buf = self._thread_buffer(self.alignment)
            addr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
            got = pread(fd, addr, self.alignment, 0)
        except (OSError, ValueError, BufferError) as exc:
            return "O_DIRECT probe failed (%s); using buffered I/O" % (exc,)
        if got < 0:
            err = ctypes.get_errno()
            return ("O_DIRECT probe failed (%s); using buffered I/O"
                    % os.strerror(err))
        return None

    # -- reads ------------------------------------------------------------
    def _thread_buffer(self, nbytes: int) -> mmap.mmap:
        buf = getattr(self._tls, "buf", None)
        if buf is not None and len(buf) >= nbytes:
            return buf
        size = max(nbytes, self.alignment)
        size = -(-size // self.alignment) * self.alignment
        fresh = mmap.mmap(-1, size)  # anonymous: page-aligned base address
        if buf is not None:
            buf.close()
        self._tls.buf = fresh
        return fresh

    def _read_o_direct(self, offset: int, nbytes: int) -> bytes:
        start, window, inner = aligned_window(offset, nbytes, self.alignment)
        buf = self._thread_buffer(window)
        base = ctypes.addressof(ctypes.c_char.from_buffer(buf))
        done = 0
        while done < window:
            got = self._pread(self.fd, base + done, window - done, start + done)
            if got < 0:
                err = ctypes.get_errno()
                raise OSError(err, "O_DIRECT pread failed at %d: %s"
                              % (start + done, os.strerror(err)))
            if got == 0:
                raise IOError(
                    "short read from %s: wanted %d at %d, got %d"
                    % (self.path, nbytes, offset, done))
            done += got
        data = bytes(buf[inner:inner + nbytes])
        self.device_bytes_read += window
        return data

    def read_at(self, offset: int, nbytes: int) -> bytes:
        if nbytes <= 0:
            return b""
        if self.mode == "o_direct":
            data = self._read_o_direct(offset, nbytes)
        else:
            data = os.pread(self.fd, nbytes, offset)
            if len(data) != nbytes:
                raise IOError(
                    "short read from %s: wanted %d at %d, got %d"
                    % (self.path, nbytes, offset, len(data)))
            self.device_bytes_read += nbytes
        with self._lock:
            self.bytes_read += nbytes
        return data

    def stats(self) -> dict:
        return {
            "mode": self.mode,
            "direct_requested": self.direct_requested,
            "alignment": self.alignment,
            "device_bytes_read": self.device_bytes_read,
            "fallbacks": list(self.fallbacks),
        }

    def close(self) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        if self._tls is not None:
            buf = getattr(self._tls, "buf", None)
            if buf is not None:
                buf.close()
                self._tls.buf = None
            self._tls = None
