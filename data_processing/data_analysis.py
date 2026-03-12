from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Iterable


def _safe_get(mapping: dict, key: str, default: str = "N/A") -> str:
    value = mapping.get(key, default)
    if value is None:
        return default
    return str(value)


def _extract_duration_ms(trace_events: list[dict]) -> str:
    timestamps = [event.get("ts") for event in trace_events if isinstance(event.get("ts"), (int, float))]
    if len(timestamps) < 2:
        return "N/A"
    duration_ms = (max(timestamps) - min(timestamps)) / 1000.0
    return f"{duration_ms:.2f}"


def _build_text_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, value in enumerate(row):
            widths[idx] = max(widths[idx], len(str(value)))

    def fmt_row(values: list[str]) -> str:
        return " | ".join(str(value).ljust(widths[idx]) for idx, value in enumerate(values))

    separator = "-+-".join("-" * width for width in widths)
    lines = [fmt_row(headers), separator]
    lines.extend(fmt_row(row) for row in rows)
    return "\n".join(lines)


def _maybe_generate_plot(rows: list[list[str]], output_dir: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except Exception:
        return

    labels = []
    durations = []
    for row in rows:
        # Script + run type is compact enough for x-axis labels.
        labels.append(f"{row[1]}:{row[4]}")
        try:
            durations.append(float(row[6]))
        except Exception:
            durations.append(0.0)

    if not labels:
        return

    plt.figure(figsize=(max(8, len(labels) * 0.7), 4.8))
    plt.bar(labels, durations)
    plt.title("Trace Duration (ms) per Run")
    plt.xlabel("Script:Type")
    plt.ylabel("Duration (ms)")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(output_dir / "duration_ms.png", dpi=150)
    plt.close()


def create_table_plots(charts_available: Iterable[str], mode: str) -> tuple[str, str]:
    files = [Path(path) for path in charts_available]

    timestamp = datetime.now().strftime("%Y_%m_%d-%H_%M_%S")
    output_dir = Path("benchmark_results") / mode / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)

    if not files:
        table = "No benchmark trace files were selected."
        (output_dir / "summary.txt").write_text(table, encoding="utf-8")
        return table, str(output_dir)

    headers = [
        "GPU",
        "Script",
        "Model",
        "Params",
        "Type",
        "Events",
        "Duration(ms)",
        "File",
    ]
    rows: list[list[str]] = []

    for file_path in files:
        try:
            payload = json.loads(file_path.read_text(encoding="utf-8"))
        except Exception as exc:
            rows.append(["N/A", "N/A", "N/A", "N/A", "error", "0", "N/A", f"{file_path.name} ({exc})"])
            continue

        benchmark_info = payload.get("benchmark_info", {})
        trace_events = payload.get("traceEvents", [])
        script_name = file_path.parent.parent.parent.name if len(file_path.parents) >= 4 else "N/A"
        model_name = file_path.parent.parent.name if len(file_path.parents) >= 3 else "N/A"
        params_name = file_path.parent.name if len(file_path.parents) >= 2 else "N/A"
        run_type = file_path.stem.split("_")[-1] if "_" in file_path.stem else file_path.stem

        row = [
            _safe_get(benchmark_info, "gpu_name"),
            script_name,
            model_name,
            params_name,
            run_type,
            str(len(trace_events) if isinstance(trace_events, list) else 0),
            _extract_duration_ms(trace_events if isinstance(trace_events, list) else []),
            file_path.name,
        ]
        rows.append(row)

    rows.sort(key=lambda item: (item[0], item[1], item[2], item[3], item[4], item[7]))

    table_string = _build_text_table(headers, rows)
    (output_dir / "summary.txt").write_text(table_string, encoding="utf-8")
    _maybe_generate_plot(rows, output_dir)

    return table_string, str(output_dir)
