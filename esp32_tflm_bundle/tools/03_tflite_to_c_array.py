#!/usr/bin/env python3
# REMARKS: Converts cnn1_int8.tflite into C/C++ source files for ESP32 firmware embedding.

from __future__ import annotations

import argparse
from pathlib import Path


def format_hex_bytes(data: bytes, cols: int = 12):
    rows = []
    row = []
    for i, b in enumerate(data, start=1):
        row.append(f'0x{b:02x}')
        if i % cols == 0:
            rows.append(', '.join(row))
            row = []
    if row:
        rows.append(', '.join(row))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description='Convert TFLite model into ESP32 C array files')
    parser.add_argument('--tflite', default='esp32_tflm_bundle/artifacts/cnn1_int8.tflite')
    parser.add_argument('--out-h', default='esp32_tflm_bundle/artifacts/cnn1_model_data.h')
    parser.add_argument('--out-cc', default='esp32_tflm_bundle/artifacts/cnn1_model_data.cc')
    parser.add_argument('--symbol', default='g_cnn1_int8_tflite')
    args = parser.parse_args()

    data = Path(args.tflite).read_bytes()
    rows = format_hex_bytes(data)

    h_text = (
        '// REMARKS: Declares the embedded INT8 TFLite model byte array for ESP32 firmware.\n'
        '#pragma once\n\n'
        '#include <cstdint>\n\n'
        f'extern const unsigned char {args.symbol}[];\n'
        f'extern const unsigned int {args.symbol}_len;\n'
    )

    cc_lines = [
        '// REMARKS: Defines the embedded INT8 TFLite model byte array for ESP32 firmware.',
        '#include "cnn1_model_data.h"',
        '',
        f'alignas(16) const unsigned char {args.symbol}[] = {{',
    ]
    for idx, line in enumerate(rows):
        suffix = ',' if idx < len(rows) - 1 else ''
        cc_lines.append(f'    {line}{suffix}')
    cc_lines.append('};')
    cc_lines.append(f'const unsigned int {args.symbol}_len = {len(data)};')

    out_h = Path(args.out_h)
    out_cc = Path(args.out_cc)
    out_h.parent.mkdir(parents=True, exist_ok=True)
    out_cc.parent.mkdir(parents=True, exist_ok=True)
    out_h.write_text(h_text, encoding='ascii')
    out_cc.write_text('\n'.join(cc_lines) + '\n', encoding='ascii')

    print(f'Wrote: {out_h}')
    print(f'Wrote: {out_cc}')


if __name__ == '__main__':
    main()
