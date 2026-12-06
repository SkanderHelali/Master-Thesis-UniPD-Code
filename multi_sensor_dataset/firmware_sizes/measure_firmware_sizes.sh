#!/usr/bin/env bash
# measure_firmware_sizes.sh: flash and static RAM of the Arduino UNO firmware builds, from the linker.
# This compiles the sketches as they are in the repository and records what avr-size reports.
#
# Needs arduino-cli with the arduino:avr platform installed (no board is needed, nothing is uploaded):
#     ARDUINO_CLI=/path/to/arduino-cli ./measure_firmware_sizes.sh
# The sketches are copied to a temporary directory first, so nothing is written into the sketch folders.
# Output: firmware_sizes.tsv beside this script, one row per build:
#   flash_bytes = text + data (what the IDE prints as "Sketch uses"), ram_static_bytes = data + bss ("Global variables
#   use"), ram_left_bytes = ram_max − ram_static (what is left for the stack and the heap; the firmware has no heap).
# The figures depend on the compiler and the core, which are recorded in every row.
set -euo pipefail
export LC_ALL=C LANG=C
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"                         # the repository root
CLI="${ARDUINO_CLI:-arduino-cli}"
FQBN=arduino:avr:uno
FLASH_MAX=32256                                           # the UNO's 32 KiB less its 512-byte bootloader
RAM_MAX=2048
OUT="$HERE/firmware_sizes.tsv"

# name <TAB> sketch directory (relative to the repository root) <TAB> the .ino's base name
BUILDS=$'wavelet_bmp280\tacquisition/arduino_wavelet/arduino_filters\tarduino_filters
wavelet_generic\tacquisition/arduino_wavelet/arduino_filters/generic_arduino_filters\tgeneric_arduino_filters
quantizing_generic\tacquisition/arduino_quantizing/arduino_filters/generic_arduino_filters\tgeneric_arduino_filters'

core=$("$CLI" core list | awk '$1 == "arduino:avr" {print $2}')
[ -n "$core" ] || { echo "arduino:avr is not installed for $CLI" >&2; exit 1; }
data_dir=$("$CLI" config get directories.data)
size=$(ls "$data_dir"/packages/arduino/tools/avr-gcc/*/bin/avr-size | tail -n 1)
gcc=$("${size%avr-size}avr-gcc" -dumpversion)
cli=$("$CLI" version | grep -o '[0-9][0-9.]*' | head -n 1)

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
printf 'build\tsource\tflash_bytes\tdata_bytes\tbss_bytes\tram_static_bytes\tram_left_bytes\tflash_max\tram_max\tavr_gcc\tarduino_avr_core\tarduino_cli\n' > "$OUT"
while IFS=$'\t' read -r name src ino; do
    sk="$tmp/$name/$ino"
    mkdir -p "$sk"
    find "$ROOT/$src" -maxdepth 1 -type f \( -name '*.ino' -o -name '*.cpp' -o -name '*.h' \) -exec cp {} "$sk/" \;
    "$CLI" compile --fqbn "$FQBN" --output-dir "$tmp/$name/out" "$sk" > "$tmp/$name/compile.log" 2>&1 \
        || { cat "$tmp/$name/compile.log" >&2; exit 1; }
    read -r text data bss _ < <("$size" "$tmp/$name/out/$ino.ino.elf" | tail -n 1)
    printf '%s\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%s\t%s\t%s\n' "$name" "$src" "$((text + data))" "$data" "$bss" \
        "$((data + bss))" "$((RAM_MAX - data - bss))" "$FLASH_MAX" "$RAM_MAX" "$gcc" "$core" "$cli" >> "$OUT"
done <<< "$BUILDS"
column -t -s $'\t' "$OUT"
