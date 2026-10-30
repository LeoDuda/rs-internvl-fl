#!/usr/bin/env python3
"""Patch NVFlare's get_host_gpu_ids() to honor MIG devices (MIG fix).

NVFlare's SimulatorRunner validates --gpu_config against get_host_gpu_ids()
(nvflare/fuel/utils/gpu_utils.py), which runs `nvidia-smi --query-gpu=index`
and reports *physical* GPU indices only (0..3 on a 4-GPU node). When Slurm
allocates 8 `1g.5gb` MIG instances, gpu_config `0..7` therefore fails with

    SimulatorRunner - ERROR - These GPUs are not available: ['4', '5', '6', '7']

This patch makes get_host_gpu_ids() return, in order of preference:

1. the job's CUDA_VISIBLE_DEVICES (set by Slurm for MIG, usually the instance
   UUIDs), else
2. the MIG instance UUIDs listed by `nvidia-smi -L` (for clusters that do not
   set CUDA_VISIBLE_DEVICES), else
3. the physical GPU indices (unchanged full-GPU behaviour).

The client worker then sets CUDA_VISIBLE_DEVICES to exactly one of these ids,
so each client lands on its own MIG slice. Idempotent: safe to run on every
job start. Must run with the nvflare venv activated.
"""
import pathlib
import re
import sys


def main() -> int:
    try:
        import nvflare.fuel.utils.gpu_utils as m
    except ImportError:
        print("[!] nvflare not importable - activate the venv first", file=sys.stderr)
        return 1

    target = pathlib.Path(m.__file__)
    src = target.read_text()

    if "CUDA_VISIBLE_DEVICES" in src:
        print(f"[ok] already patched: {target}")
        return 0

    func = re.compile(
        r"^def get_host_gpu_ids.*?:\n.*?(?=^def |\Z)",
        re.MULTILINE | re.DOTALL,
    )
    replacement = (
        'def get_host_gpu_ids() -> List:\n'
        '    """Gets GPU IDs.\n'
        '\n'
        '    Note:\n'
        '        Only supports nvidia-smi now.\n'
        '    """\n'
        '    devices = os.environ.get("CUDA_VISIBLE_DEVICES")\n'
        '    if devices and devices.strip() and devices.strip() != "-1":\n'
        '        return [x.strip() for x in devices.split(",")]\n'
        '    mig_ids = _get_mig_instance_ids()\n'
        '    if mig_ids:\n'
        '        return mig_ids\n'
        '    result = use_nvidia_smi("index")\n'
        '    gpu_ids = []\n'
        '    if result:\n'
        '        for i in result[1:]:\n'
        '            gpu_ids.append(str(i))\n'
        '    return gpu_ids\n'
        '\n'
        '\n'
        'def _get_mig_instance_ids() -> List:\n'
        '    if not has_nvidia_smi():\n'
        '        return []\n'
        '    result = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)\n'
        '    if result.returncode != 0:\n'
        '        return []\n'
        '    ids = []\n'
        '    for line in result.stdout.splitlines():\n'
        '        m = re.search(r"\\(UUID:\\s*(MIG-[^)]+)\\)", line)\n'
        '        if m:\n'
        '            ids.append(m.group(1))\n'
        '    return ids\n'
    )

    if not func.search(src):
        print(f"[!] could not locate get_host_gpu_ids() in {target}; not patching", file=sys.stderr)
        return 1

    src = func.sub(lambda _: replacement, src, count=1)
    if not re.search(r"^import os\n", src, re.MULTILINE):
        src = src.replace("import subprocess\n", "import os\nimport subprocess\n", 1)
    if not re.search(r"^import re\n", src, re.MULTILINE):
        src = src.replace("import os\nimport subprocess\n", "import os\nimport re\nimport subprocess\n", 1)

    target.write_text(src)
    print(f"[ok] patched {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
