import functools
import os
import re
import shutil
import subprocess


@functools.lru_cache(maxsize=1)
def _resolve_nvidia_smi_path():
    smi_path = shutil.which("nvidia-smi")
    if smi_path:
        return smi_path

    windows_candidates = (
        r"C:\Windows\System32\nvidia-smi.exe",
        r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
    )
    for candidate in windows_candidates:
        if os.path.exists(candidate):
            return candidate
    return None


def _run_nvidia_smi(args, timeout=8):
    smi_path = _resolve_nvidia_smi_path()
    if smi_path is None:
        return None, "nvidia-smi executable not found."

    try:
        result = subprocess.run(
            [smi_path, *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return None, "nvidia-smi command timed out."
    except OSError as exc:
        return None, f"Unable to execute nvidia-smi: {exc}"

    if result.returncode != 0:
        error = (result.stderr or result.stdout).strip()
        if not error:
            error = "unknown nvidia-smi error"
        return None, f"nvidia-smi failed: {error}"

    return result.stdout, None


def get_nvidia_driver():
    stdout, error = _run_nvidia_smi([])
    if error:
        return "NVIDIA-SMI unknown  Driver Version: unknown  CUDA Version: unknown"

    match = re.search(
        r"NVIDIA-SMI\s+([^\s|]+).*?Driver Version:\s*([^\s|]+).*?CUDA Version:\s*([^\s|]+)",
        stdout,
        re.IGNORECASE | re.DOTALL,
    )
    if not match:
        return "NVIDIA-SMI unknown  Driver Version: unknown  CUDA Version: unknown"

    smi_ver, driver_ver, cuda_ver = match.groups()
    return f"NVIDIA-SMI {smi_ver}  Driver Version: {driver_ver}  CUDA Version: {cuda_ver}"


def parse_driver_info(driver_info):
    if not isinstance(driver_info, str):
        driver_info = ""

    match = re.search(
        r"NVIDIA-SMI\s+([^\s|]+).*?Driver Version:\s*([^\s|]+).*?CUDA Version:\s*([^\s|]+)",
        driver_info,
        re.IGNORECASE | re.DOTALL,
    )
    if match:
        smi_ver, driver_ver, cuda_ver = match.groups()
    else:
        smi_ver, driver_ver, cuda_ver = ("unknown", "unknown", "unknown")

    return (
        "nvidia-smi",
        smi_ver.lower(),
        "driver version",
        driver_ver.lower(),
        "cuda version",
        cuda_ver.lower(),
    )


def get_nvidia_device_id(device_index):
    if device_index is None or device_index < 0:
        return "UUID unavailable"

    stdout, _ = _run_nvidia_smi(["--query-gpu=uuid", "--format=csv,noheader,nounits"])
    if stdout:
        uuids = [line.strip() for line in stdout.splitlines() if line.strip()]
        if device_index < len(uuids):
            return uuids[device_index]

    try:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        device_uuid = pynvml.nvmlDeviceGetUUID(handle)
        if isinstance(device_uuid, bytes):
            device_uuid = device_uuid.decode("utf-8", errors="replace")
        return str(device_uuid)
    except Exception:
        return "UUID unavailable"


def get_pcie_info(device_index):
    if device_index is None or device_index < 0:
        return "unknown"

    stdout, _ = _run_nvidia_smi(
        [
            "--query-gpu=index,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current",
            "--format=csv,noheader,nounits",
        ]
    )
    if not stdout:
        return "unknown"

    for line in stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 4:
            continue
        idx, gen_current, _gen_max, width_current = parts[:4]
        if idx == str(device_index):
            return f"{gen_current}x{width_current}"
    return "unknown"
