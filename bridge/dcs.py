"""ctypes bindings to macOS Dictionary Services.

Public API: DCSCopyTextDefinition. Private (stable since 10.5, used by many
dictionary tools): DCSCopyAvailableDictionaries, DCSDictionaryGetIdentifier,
DCSCopyRecordsForSearchString, DCSRecordCopyData. The private record API is what
lets us (a) target one dictionary and (b) see every matching entry, so we can keep
only the Oxford Spanish->English side instead of whatever matches first.

All calls are serialized with a lock; each takes ~1-3 ms.
"""
from __future__ import annotations

import ctypes
import threading
from ctypes import c_bool, c_char_p, c_long, c_longlong, c_uint32, c_ulonglong, c_void_p

_CS = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreServices.framework/CoreServices")
_CF = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
_UTF8 = 0x08000100
_LOCK = threading.Lock()

# DCSCopyRecordsForSearchString search methods (empirically): 0 = exact (with the
# dictionary's own lemmatizer), 1 = prefix, 2 = common prefix.
EXACT, PREFIX = 0, 1
# DCSRecordCopyData versions: 0 = entry XHTML, 3 = plain text.
XML, TEXT = 0, 3


class CFRange(ctypes.Structure):
    _fields_ = [("location", c_long), ("length", c_long)]


def _fn(lib, name, restype, argtypes):
    f = getattr(lib, name, None)
    if f is not None:
        f.restype, f.argtypes = restype, argtypes
    return f


CFRelease = _fn(_CF, "CFRelease", None, [c_void_p])
CFStringCreateWithBytes = _fn(_CF, "CFStringCreateWithBytes", c_void_p,
                              [c_void_p, c_char_p, c_long, c_uint32, c_bool])
CFStringGetLength = _fn(_CF, "CFStringGetLength", c_long, [c_void_p])
CFStringGetMaximumSizeForEncoding = _fn(_CF, "CFStringGetMaximumSizeForEncoding", c_long, [c_long, c_uint32])
CFStringGetCString = _fn(_CF, "CFStringGetCString", c_bool, [c_void_p, c_char_p, c_long, c_uint32])
CFArrayGetCount = _fn(_CF, "CFArrayGetCount", c_long, [c_void_p])
CFArrayGetValueAtIndex = _fn(_CF, "CFArrayGetValueAtIndex", c_void_p, [c_void_p, c_long])
CFSetGetCount = _fn(_CF, "CFSetGetCount", c_long, [c_void_p])
CFSetGetValues = _fn(_CF, "CFSetGetValues", None, [c_void_p, ctypes.POINTER(c_void_p)])

DCSCopyTextDefinition = _fn(_CS, "DCSCopyTextDefinition", c_void_p, [c_void_p, c_void_p, CFRange])
DCSCopyAvailableDictionaries = _fn(_CS, "DCSCopyAvailableDictionaries", c_void_p, [])
DCSDictionaryGetIdentifier = _fn(_CS, "DCSDictionaryGetIdentifier", c_void_p, [c_void_p])
DCSDictionaryGetName = _fn(_CS, "DCSDictionaryGetName", c_void_p, [c_void_p])
DCSCopyRecordsForSearchString = _fn(_CS, "DCSCopyRecordsForSearchString", c_void_p,
                                    [c_void_p, c_void_p, c_ulonglong, c_longlong])
DCSRecordCopyData = _fn(_CS, "DCSRecordCopyData", c_void_p, [c_void_p, c_long])
DCSRecordGetHeadword = _fn(_CS, "DCSRecordGetHeadword", c_void_p, [c_void_p])

PRIVATE_API = all((DCSCopyAvailableDictionaries, DCSDictionaryGetIdentifier,
                   DCSCopyRecordsForSearchString, DCSRecordCopyData))


def _cfstr(s: str) -> int:
    b = s.encode("utf-8")
    return CFStringCreateWithBytes(None, b, len(b), _UTF8, False)


def _pystr(ref) -> str | None:
    if not ref:
        return None
    n = CFStringGetMaximumSizeForEncoding(CFStringGetLength(ref), _UTF8) + 1
    buf = ctypes.create_string_buffer(n)
    if not CFStringGetCString(ref, buf, n, _UTF8):
        return None
    return buf.value.decode("utf-8")


class Dictionary:
    def __init__(self, ref: int, identifier: str, name: str):
        self.ref, self.identifier, self.name = ref, identifier, name

    def __repr__(self) -> str:
        return f"Dictionary({self.identifier!r})"


_DICTS: dict[str, Dictionary] | None = None
_AVAIL_SET = None  # keep the CFSet alive: it owns the dictionary refs


def dictionaries() -> dict[str, Dictionary]:
    """All installed dictionaries keyed by identifier (private API)."""
    global _DICTS, _AVAIL_SET
    if _DICTS is not None:
        return _DICTS
    _DICTS = {}
    if not PRIVATE_API:
        return _DICTS
    with _LOCK:
        _AVAIL_SET = DCSCopyAvailableDictionaries()
        if not _AVAIL_SET:
            return _DICTS
        n = CFSetGetCount(_AVAIL_SET)
        vals = (c_void_p * n)()
        CFSetGetValues(_AVAIL_SET, vals)
        for ref in vals:
            ident = _pystr(DCSDictionaryGetIdentifier(ref)) or ""
            name = _pystr(DCSDictionaryGetName(ref)) if DCSDictionaryGetName else ""
            _DICTS[ident] = Dictionary(ref, ident, name or ident)
    return _DICTS


def records(d: Dictionary, term: str, method: int = EXACT, limit: int = 24,
            version: int = XML) -> list[tuple[str, str]]:
    """[(headword, data)] for every record matching `term` in dictionary `d`."""
    if not term or not PRIVATE_API:
        return []
    out: list[tuple[str, str]] = []
    with _LOCK:
        s = _cfstr(term)
        try:
            arr = DCSCopyRecordsForSearchString(d.ref, s, method, limit)
        finally:
            CFRelease(s)
        if not arr:
            return out
        try:
            for i in range(CFArrayGetCount(arr)):
                rec = CFArrayGetValueAtIndex(arr, i)
                data_ref = DCSRecordCopyData(rec, version)
                try:
                    data = _pystr(data_ref)
                finally:
                    if data_ref:
                        CFRelease(data_ref)
                if data:
                    out.append((_pystr(DCSRecordGetHeadword(rec)) or "", data))
        finally:
            CFRelease(arr)
    return out


def headwords(d: Dictionary, term: str, limit: int = 24) -> list[str]:
    """Headwords of the records matching `term`, without copying the entries (0.05-1 ms)."""
    if not term or not PRIVATE_API:
        return []
    out: list[str] = []
    with _LOCK:
        s = _cfstr(term)
        try:
            arr = DCSCopyRecordsForSearchString(d.ref, s, EXACT, limit)
        finally:
            CFRelease(s)
        if arr:
            try:
                for i in range(CFArrayGetCount(arr)):
                    out.append(_pystr(DCSRecordGetHeadword(CFArrayGetValueAtIndex(arr, i))) or "")
            finally:
                CFRelease(arr)
    return [h for h in out if h]


def text_definition(term: str, d: Dictionary | None = None) -> str | None:
    """Public API: first plain-text definition across active dictionaries (or `d`)."""
    if not term:
        return None
    with _LOCK:
        s = _cfstr(term)
        try:
            ref = DCSCopyTextDefinition(d.ref if d else None, s, CFRange(0, len(term)))
        finally:
            CFRelease(s)
        try:
            return _pystr(ref)
        finally:
            if ref:
                CFRelease(ref)
