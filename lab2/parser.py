from __future__ import annotations

import re
from grid import Grid3D


def parse_data_file(path: str) -> Grid3D:
    with open(path, encoding="utf-8") as f:
        content = f.read()
    
    z_pattern = re.compile(r'z\s*=\s*([\d.+-]+)', re.IGNORECASE)
    blocks = z_pattern.split(content)[1:]
    
    z_values = []
    matrices = []
    xs = None
    ys = None
    
    for i in range(0, len(blocks), 2):
        z_val = float(blocks[i])
        block_text = blocks[i + 1]
        
        lines = [l.strip() for l in block_text.strip().split('\n') if l.strip()]

        header = lines[0].split()
        block_xs = [float(x) for x in header if _is_number(x)]
        if xs is None:
            xs = block_xs
        
        matrix = []
        block_ys = []
        
        for line in lines[1:]:
            tokens = line.split()
            if len(tokens) > 1 and _is_number(tokens[0]):
                block_ys.append(float(tokens[0]))
                matrix.append([float(v) for v in tokens[1:]])
        
        if ys is None:
            ys = block_ys
        
        z_values.append(z_val)
        matrices.append(matrix)
    
    sorted_data = sorted(zip(z_values, matrices))
    z_values = [z for z, _ in sorted_data]
    matrices = [m for _, m in sorted_data]
    
    return Grid3D(x=xs, y=ys, z=z_values, values=matrices)


def _is_number(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False
