import pathlib
p = pathlib.Path(r'C:\Users\asazile_uwu_furry520\OneDrive\Desktop\高科大\選課\115-1\破專題\pipeline\src\eqforecast\hazard.py')
lines = p.read_text(encoding='utf-8').splitlines(keepends=True)
lines[375] = '    factor = _get_precursor_factor(t0, cat.grid)\n'
lines.insert(376, '    return prm.mu * bg * factor, prm.K * st * factor\n')
p.write_text(''.join(lines), encoding='utf-8')
