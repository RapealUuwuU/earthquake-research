import sys
sys.path.insert(0, '.')
with open('hazard.py', 'r', encoding='utf-8') as f:
    lines = f.readlines()
# Find the line index of 'DAY = np.timedelta64(1, "D")'
for i, line in enumerate(lines):
    if line.strip().startswith('DAY = np.timedelta64'):
        day_line_idx = i
        break
else:
    day_line_idx = None
if day_line_idx is not None:
    # Insert after this line
    insert_idx = day_line_idx + 1
    precursor_block = '''
from pathlib import Path

# Precursor data loading (global cache)
_PRECURSOR_GNSS_SSE_VALLEY = None
_PRECURSOR_QUIESCENCE = None
_PRECURSOR_LOADED = False

def _load_precursor_data():
    global _PRECURSOR_GNSS_SSE_VALLEY, _PRECURSOR_QUIESCENCE, _PRECURSOR_LOADED
    if _PRECURSOR_LOADED:
        return
    base = Path(__file__).resolve().parents[2] / "pipeline" / "data" / "precursors"
    try:
        _PRECURSOR_GNSS_SSE_VALLEY = pd.read_parquet(base / "features_gnss_sse_valley.parquet")
        _PRECURSOR_QUIESCENCE = pd.read_parquet(base / "features_quiescence.parquet")
        # Ensure time_bin is datetime for easy merging
        _PRECURSOR_GNSS_SSE_VALLEY['time'] = pd.to_datetime(_PRECURSOR_GNSS_SSE_VALLEY['time_bin'])
        _PRECURSOR_QUIESCENCE['time'] = pd.to_datetime(_PRECURSOR_QUIESCENCE['time_bin'])
        _PRECURSOR_LOADED = True
    except Exception as e:
        # If loading fails, we continue without precursor adjustment
        print(f"Warning: Could not load precursor data: {e}")

def _get_precursor_factor(t0, grid):
    """Return multiplicative factor array (shape grid.shape) based on precursor features.
    t0: datetime64[us] or Timestamp
    grid: Grid object
    """
    _load_precursor_data()
    if not _PRECURSOR_LOADED:
        return np.ones(grid.shape, dtype=float)
    # Convert t0 to date
    t0_dt = pd.to_datetime(t0)
    t0_date = t0_dt.normalize()  # midnight
    # Get grid bin coordinates
    lat_bins = grid.lat_min + np.arange(grid.shape[0]) * grid.deg
    lon_bins = grid.lon_min + np.arange(grid.shape[1]) * grid.deg
    # Create meshgrid of bin centers
    lat_mesh, lon_mesh = np.meshgrid(lat_bins, lon_bins, indexing='ij')
    # Flatten for easy matching
    lat_flat = lat_mesh.ravel()
    lon_flat = lon_mesh.ravel()
    # Initialize factor array
    factor = np.ones(lat_flat.shape, dtype=float)
    # Coefficients (from JSON for M3.5)
    beta_sse_h = 0.01957419239177367   # gnss_sse_valley -> sse_h
    beta_q52   = 0.054251546558727846  # quiescence -> q52
    # GNSS SSE valley
    df_g = _PRECURSOR_GNSS_SSE_VALLEY[_PRECURSOR_GNSS_SSE_VALLEY['time'] == t0_date]
    if not df_g.empty:
        # Create a dict mapping (lat_bin, lon_bin) to sse_h
        mapping = {}
        for _, row in df_g.iterrows():
            key = (row['lat_bin'], row['lon_bin'])
            mapping[key] = row['sse_h']
        # Apply to each grid cell
        for i, (lat, lon) in enumerate(zip(lat_flat, lon_flat)):
            val = mapping.get((lat, lon), 0.0)
            factor[i] *= np.exp(beta_sse_h * val)
    # Quiescence
    df_q = _PRECURSOR_QUIESCENCE[_PRECURSOR_QUIESCENCE['time'] == t0_date]
    if not df_q.empty:
        mapping = {}
        for _, row in df_q.iterrows():
            key = (row['lat_bin'], row['lon_bin'])
            mapping[key] = row['q52']
        for i, (lat, lon) in enumerate(zip(lat_flat, lon_flat)):
            val = mapping.get((lat, lon), 0.0)
            factor[i] *= np.exp(beta_q52 * val)
    # Reshape to grid shape
    return factor.reshape(grid.shape)
'''
    lines.insert(insert_idx, precursor_block)
# Now modify expected_ref function
# Find the line with 'return prm.mu * bg, prm.K * st'
for i, line in enumerate(lines):
    if line.strip().startswith('return prm.mu * bg, prm.K * st'):
        indent = len(line) - len(line.lstrip())
        lines[i] = ' ' * indent + 'factor = _get_precursor_factor(t0, cat.grid)\\n'
        lines.insert(i+1, ' ' * indent + 'return prm.mu * bg * factor, prm.K * st * factor')
        break
with open('hazard.py', 'w', encoding='utf-8') as f:
    f.writelines(lines)
