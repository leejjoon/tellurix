"""Per-line position shifts measured from observed spectra, applied at read time.

Experimental (docs/line_intensity_corrections.md, "H2O positions: a held-out table").
A feature whose observed - model offset repeats across spectra, instruments and
sites is off in the line data: AER v3.9 and HITRAN2024 agree on the positions, so
the shift has to come from the observations. ``scripts/build_line_position_table.py``
turns the per-feature offsets of ``scripts/measure_line_offsets.py`` into one
shift per member line, and :class:`AERLineDatabase` adds it to ``nu_lines``.

The shift is a fixed wavenumber, i.e. it treats the error as one of position. If it
is the pressure shift's instead, it is right only at the pressure it was measured at
(Kitt Peak); which it is is not settled.

Off by default. A run records the table's SHA-256 (:func:`line_position_provenance`);
a record without the key used the line list's positions.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from .line_strength import match_lines

_TABLES: dict = {}


@dataclass(frozen=True)
class LinePositionTable:
    """Per-line position shifts (cm-1) keyed by molecule, isotopologue, position and E''."""

    molecule_id: np.ndarray
    isotope: np.ndarray
    wavenumber_cm1: np.ndarray
    elower_cm1: np.ndarray
    shift_cm1: np.ndarray
    provenance: dict

    def __post_init__(self) -> None:
        arrays = (self.molecule_id, self.isotope, self.wavenumber_cm1, self.elower_cm1, self.shift_cm1)
        if len({np.shape(a) for a in arrays}) != 1 or np.ndim(self.wavenumber_cm1) != 1:
            raise ValueError("a line-position table needs five arrays of one length")
        if np.any(np.diff(self.wavenumber_cm1) < 0.0):
            raise ValueError("a line-position table must be sorted by wavenumber")
        if np.any(~np.isfinite(self.shift_cm1)):
            raise ValueError("position shifts must be finite")

    @classmethod
    def load(cls, path: str | Path) -> "LinePositionTable":
        """Read a table written by :meth:`save`, cached by path, size and mtime."""

        path = Path(path)
        status = path.stat()
        key = (str(path.resolve()), status.st_size, status.st_mtime_ns)
        if key not in _TABLES:
            with np.load(path, allow_pickle=False) as data:
                _TABLES[key] = cls(
                    molecule_id=data["molecule_id"], isotope=data["isotope"],
                    wavenumber_cm1=data["wavenumber_cm1"], elower_cm1=data["elower_cm1"],
                    shift_cm1=data["shift_cm1"], provenance=json.loads(str(data["provenance"])))
        return _TABLES[key]

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as stream:
            np.savez_compressed(
                stream, molecule_id=self.molecule_id, isotope=self.isotope,
                wavenumber_cm1=self.wavenumber_cm1, elower_cm1=self.elower_cm1,
                shift_cm1=self.shift_cm1, provenance=json.dumps(self.provenance, sort_keys=True))
        return path

    def shifts(self, molecule_id: int, isotope, wavenumber_cm1, elower_cm1):
        """Each line's shift, 0 where the table has no entry, and the mask of lines found."""

        return match_lines(self.molecule_id, self.isotope, self.wavenumber_cm1, self.elower_cm1,
                           self.shift_cm1, 0.0, molecule_id, isotope, wavenumber_cm1, elower_cm1)


def line_position_provenance(table: str | Path | None) -> dict:
    """What a run record says about its line positions: nothing when it used the list's."""

    if table is None:
        return {}
    path = Path(table)
    loaded = LinePositionTable.load(path)
    return {"line_position_table": path.name,
            "line_position_table_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "line_position_built_from": json.dumps(loaded.provenance.get("built_from"), sort_keys=True)}
