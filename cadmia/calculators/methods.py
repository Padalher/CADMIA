"""Functional registry: which methods carry their own dispersion, are composite, or Minnesota."""
from __future__ import annotations

import re
from typing import Optional

_OWN_DISPERSION = {
    "wB97X-D3", "wB97X-D3BJ", "wB97X-D", "wB97X-V", "wB97M-V", "wB97M-D3BJ", "wB97X-D4",
    "B97-D3", "B97M-V",
}
_COMPOSITE = {"r2SCAN-3c", "B97-3c", "PBEh-3c", "HF-3c", "wB97X-3c"}
_MINNESOTA = {"M06-2X", "M06", "M06-L", "MN15"}
_NOT_IN_GAUSSIAN16 = {
    "wB97X-D3", "wB97X-D3BJ", "wB97X-V", "wB97M-V", "wB97M-D3BJ", "wB97X-D4", "B97M-V",
}


def normalize(name: str) -> str:
    """Lowercase alphanumerics only, so ``wB97X-D3`` and ``wb97xd3`` compare equal."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _members(names: set) -> frozenset:
    return frozenset(normalize(n) for n in names)


OWN_DISPERSION = _members(_OWN_DISPERSION)
COMPOSITE = _members(_COMPOSITE)
MINNESOTA = _members(_MINNESOTA)
NOT_IN_GAUSSIAN16 = _members(_NOT_IN_GAUSSIAN16) | COMPOSITE


def is_composite(functional: str) -> bool:
    """True for the ``-3c`` composite methods, which fix their own basis and corrections."""
    return normalize(functional) in COMPOSITE


def has_own_dispersion(functional: str) -> bool:
    """True when the functional already includes its dispersion (so none may be added)."""
    return normalize(functional) in OWN_DISPERSION


def resolve_dispersion(functional: str, dispersion: str) -> str:
    """Concrete dispersion for *dispersion* (``auto`` allowed) with *functional*.

    ``auto`` → ``none`` for own-dispersion, composite and Minnesota functionals, ``d4`` otherwise.
    An explicit ``d3bj``/``d4`` on an own-dispersion or composite functional would correct twice
    and raises.
    """
    builtin = has_own_dispersion(functional) or is_composite(functional)
    if dispersion == "auto":
        return "none" if builtin or normalize(functional) in MINNESOTA else "d4"
    if builtin and dispersion in ("d3bj", "d4"):
        raise ValueError(
            f"functional '{functional}' already includes its own dispersion: adding "
            f"'{dispersion}' would be a double dispersion correction. Use --dispersion none "
            f"(or auto where available)."
        )
    return dispersion


def gaussian_unavailable(functional: str) -> Optional[str]:
    """Why Gaussian 16 cannot run *functional*, or ``None`` when it can."""
    if normalize(functional) in COMPOSITE:
        return (f"'{functional}' is a composite method and does not exist in Gaussian 16; "
                f"use --engine orca.")
    if normalize(functional) in NOT_IN_GAUSSIAN16:
        return (f"'{functional}' does not exist in Gaussian 16 (it only has wB97XD); "
                f"use --engine orca or wB97X-D.")
    return None


ORCA_NAMES = {"m062x": "M062X", "m06l": "M06L", "m06": "M06"}
NOT_IN_ORCA = {"wb97xd", "mn15"}


def orca_name(functional: str) -> str:
    """The ORCA keyword for *functional* (``M06-2X`` is written ``M062X``); other names pass unchanged."""
    return ORCA_NAMES.get(normalize(functional), functional)


def orca_unavailable(functional: str) -> Optional[str]:
    """Why ORCA 6 cannot run *functional*, or ``None`` when it can."""
    if normalize(functional) in NOT_IN_ORCA:
        return (f"'{functional}' does not exist in ORCA 6; "
                f"use --engine gaussian or an ORCA functional such as wB97X-D3 or M062X.")
    return None
