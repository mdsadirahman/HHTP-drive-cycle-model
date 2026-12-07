"""Drive-cycle loading, column mapping, unit conversion, and validation."""

from __future__ import annotations

from io import BytesIO, StringIO
from pathlib import Path
from typing import BinaryIO, Iterable

import numpy as np
import pandas as pd

TIME_CANDIDATES = [
    "Time (s)", "Time (seconds)", "time", "Time", "t", "t (s)", "seconds"
]
SPEED_CANDIDATES = [
    "Vehicle speed (mph)", "Speed (mph)", "speed_mph", "Speed", "speed (mph)", "mph"
]


def _source_bytes(source: str | Path | bytes | BinaryIO) -> tuple[bytes, str]:
    if isinstance(source, (str, Path)):
        path = Path(source)
        return path.read_bytes(), path.name
    if isinstance(source, bytes):
        return source, "uploaded.csv"
    name = getattr(source, "name", "uploaded.csv")
    if hasattr(source, "getvalue"):
        return source.getvalue(), name
    data = source.read()
    try:
        source.seek(0)
    except Exception:
        pass
    return data, name


def read_tabular(source: str | Path | bytes | BinaryIO) -> pd.DataFrame:
    """Read CSV, text disguised as XLS, genuine XLS, or XLSX."""
    data, name = _source_bytes(source)
    suffix = Path(name).suffix.lower()

    if suffix in {".xls", ".xlsx"}:
        try:
            return pd.read_excel(BytesIO(data))
        except Exception:
            # Some source files are CSV text with an .xls extension.
            pass

    encodings = ["utf-8-sig", "utf-8", "cp1252", "latin1", "utf-16", "utf-16le", "utf-16be"]
    separators: list[str | None] = [",", "\t", ";", None]
    errors: list[str] = []
    for encoding in encodings:
        try:
            text = data.decode(encoding)
        except UnicodeDecodeError:
            continue
        for sep in separators:
            try:
                frame = pd.read_csv(StringIO(text), sep=sep, engine="python", on_bad_lines="skip")
                if frame.shape[1] >= 2 and len(frame) > 0:
                    return frame
            except Exception as exc:
                errors.append(str(exc))

    raise ValueError("Could not read the uploaded drive-cycle file as CSV, XLS, or XLSX.")


def _normalized(text: object) -> str:
    return "".join(ch.lower() for ch in str(text) if ch.isalnum())


def detect_column(columns: Iterable[object], candidates: Iterable[str]) -> object | None:
    cols = list(columns)
    normalized = {_normalized(c): c for c in cols}
    for candidate in candidates:
        if candidate in cols:
            return candidate
        hit = normalized.get(_normalized(candidate))
        if hit is not None:
            return hit
    return None


def standardize_drive_cycle(
    frame: pd.DataFrame,
    time_column: object,
    speed_column: object,
    speed_unit: str = "mph",
) -> pd.DataFrame:
    out = pd.DataFrame({
        "t_s": pd.to_numeric(frame[time_column], errors="coerce"),
        "speed_input": pd.to_numeric(frame[speed_column], errors="coerce"),
    }).dropna()

    out = out.sort_values("t_s").drop_duplicates("t_s", keep="first").reset_index(drop=True)
    if len(out) < 2:
        raise ValueError("The drive cycle must contain at least two valid time-speed rows.")
    if (out["t_s"] < 0).any():
        raise ValueError("Time values cannot be negative.")
    if (out["speed_input"] < 0).any():
        raise ValueError("Vehicle speed cannot be negative.")

    unit = speed_unit.strip().lower()
    if unit == "mph":
        mph = out["speed_input"].to_numpy(float)
    elif unit in {"km/h", "kph", "kmh"}:
        mph = out["speed_input"].to_numpy(float) / 1.609344
    elif unit in {"m/s", "mps"}:
        mph = out["speed_input"].to_numpy(float) / 0.44704
    else:
        raise ValueError(f"Unsupported speed unit: {speed_unit}")

    t = out["t_s"].to_numpy(float)
    dt = np.diff(t)
    if np.any(dt <= 0):
        raise ValueError("Time values must be strictly increasing after duplicate removal.")
    dt_median = float(np.median(dt))
    tolerance = max(1e-9, 1e-6 * abs(dt_median))
    if not np.allclose(dt, dt_median, rtol=1e-6, atol=tolerance):
        raise ValueError(
            "The current source models require a uniform timestep. "
            "Please upload a uniformly sampled drive cycle."
        )

    standardized = pd.DataFrame({"t_s": t, "speed_mph": mph})
    standardized.attrs["dt_s"] = dt_median
    return standardized


def load_standard_cycle(source: str | Path | bytes | BinaryIO, speed_unit: str = "mph") -> pd.DataFrame:
    raw = read_tabular(source)
    time_col = detect_column(raw.columns, TIME_CANDIDATES)
    speed_col = detect_column(raw.columns, SPEED_CANDIDATES)
    if time_col is None or speed_col is None:
        raise ValueError(f"Could not identify time and speed columns. Found: {list(raw.columns)}")
    return standardize_drive_cycle(raw, time_col, speed_col, speed_unit=speed_unit)


def cycle_statistics(drive: pd.DataFrame) -> dict[str, float]:
    t = drive["t_s"].to_numpy(float)
    mph = drive["speed_mph"].to_numpy(float)
    dt = float(drive.attrs.get("dt_s", np.median(np.diff(t))))
    return {
        "rows": float(len(drive)),
        "duration_s": float(t[-1] - t[0]),
        "distance_mi": float(np.sum(mph * dt / 3600.0)),
        "max_speed_mph": float(np.max(mph)),
        "mean_speed_mph": float(np.mean(mph)),
        "dt_s": dt,
    }
