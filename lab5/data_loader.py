def parse_table(raw_data):
    # Accept either bytes or str input
    if isinstance(raw_data, (bytes, bytearray)):
        raw_data = raw_data.decode('utf-8')

    lines = [line.strip() for line in raw_data.strip().split('\n') if line.strip()]
    
    if not lines:
        return None

    header = lines[0].split()
    x_coords = [float(val) for val in header[1:]]
    
    y_coords = []
    matrix = []
    
    for line in lines[1:]:
        parts = line.split()
        if not parts: continue
        
        y_coords.append(float(parts[0]))     # Первый столбец - это y
        matrix.append([float(val) for val in parts[1:]]) # Остальное - данные
        
    return x_coords, y_coords, matrix
