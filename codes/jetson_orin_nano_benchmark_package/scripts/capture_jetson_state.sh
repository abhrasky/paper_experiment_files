#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."

STATE="results/jetson_state.txt"
mkdir -p results
{
  echo "Timestamp: $(date --iso-8601=seconds)"
  echo "Kernel: $(uname -a)"
  echo "Architecture: $(uname -m)"
  echo
  echo "L4T release:"
  cat /etc/nv_tegra_release 2>/dev/null || echo "Unavailable"
  echo
  echo "JetPack package:"
  dpkg-query --show nvidia-jetpack 2>/dev/null || echo "Unavailable"
  echo
  echo "Power mode:"
  nvpmodel -q 2>&1 || echo "nvpmodel unavailable"
  echo
  echo "Clock state:"
  jetson_clocks --show 2>&1 || echo "jetson_clocks unavailable"
  echo
  echo "Python and CUDA:"
  python3 -c 'import platform, torch, ultralytics; print("Python", platform.python_version()); print("PyTorch", torch.__version__); print("Ultralytics", ultralytics.__version__); print("CUDA runtime", torch.version.cuda); print("CUDA available", torch.cuda.is_available()); print("Device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")'
  echo
  echo "Initial thermal zones:"
  for zone in /sys/class/thermal/thermal_zone*; do
    test -e "$zone/temp" || continue
    printf "%s " "$(cat "$zone/type" 2>/dev/null || basename "$zone")"
    cat "$zone/temp"
  done
} > "$STATE"

cat "$STATE"
