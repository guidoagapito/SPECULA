"""Read a Zemax file (.zmx) as an OpticalSystem.

A .zmx file is a text file: some lines on the whole system, then a block for each surface.
Each line is a keyword followed by its values. Ansys does not publish the format: the meaning
of the keywords used here comes from open source readers and from public files, and it has
not been checked with Zemax yet.

The rule is to never read a system that is different from the one in the file without
saying it: what changes the path of the rays and is not supported is an ERROR, the rest that
is left out is a WARNING.

Supported surfaces: Standard, Even Asphere, Zernike Standard Sag, Extended Polynomial, Paraxial,
Coordinate Break, and the Tilt/Decenter properties of a surface. The stop must be the first
surface that acts on the light, or a plane before it. Apertures and obstructions are not read.
"""
import os
import warnings

import numpy as np

from specula.lib.ray_tracing.optical_system import GLASSES, OpticalSystem

# Keywords of a surface that are read, or that do not change the path of the rays
# (drawing, coatings, diameters, solves and pickups: the values in the file are already solved)
READ = {'TYPE', 'COMM', 'STOP', 'CURV', 'CONI', 'DISZ', 'GLAS', 'PARM', 'XDAT', 'SCBD', 'DIAM'}
NO_EFFECT = {'SSID', 'FIMP', 'HIDE', 'MIRR', 'SLAB', 'POPS', 'COAT', 'MEMA', 'OEMA', 'FLAP', 'VPAR',
             'PPAR', 'VDSZ', 'PZUP', 'VCON', 'MAZH'}
APERTURES = {'CLAP', 'SQAP', 'ELAP', 'OBSC', 'SQOB', 'ELOB', 'OBDC', 'UDAD', 'USAP'}


def read_zmx(filename: str, pupil_diameter: float = None, glasses: dict = None) -> OpticalSystem:
    """Read a Zemax file.

    Each surface takes the name from its comment in Zemax, or 'S5' (surface number 5) if it
    has no comment. If two surfaces have the same comment, the number is added.

    Parameters
    ----------
    filename : str
        File with extension .zmx.
    pupil_diameter : float, optional
        Diameter of the entrance pupil [mm], only for the files that do not give it (for
        example those defined by the focal ratio).
    glasses : dict, optional
        {name: refractive index} of the glasses not known by OpticalSystem. The name of a
        model glass (index and Abbe number) is MODEL_index_abbe, e.g. MODEL_1.489_57.4.

    Returns
    -------
    system : OpticalSystem
        In mm and degrees, at the primary wavelength of the file.
    """
    header, blocks = _split(_read_text(filename))
    if header.get('MODE', ['SEQ'])[0] != 'SEQ':
        raise ValueError(f'{filename}: only sequential systems can be read')
    unit = header.get('UNIT', ['MM'])[0]
    if unit != 'MM':
        raise ValueError(f'{filename}: the lens unit must be mm, it is {unit}')
    if len(blocks) < 3:
        raise ValueError(f'{filename}: at least object, one surface and image are needed')
    if float((header.get('AFOC') or ['0'])[0]) != 0:
        raise ValueError(f'{filename}: afocal systems (AFOC) are not supported: in Zemax add a '
                         'Paraxial lens before the image, and turn off the afocal mode')
    n_conf = header.get('MNUM', ['1', '1'])
    if int(n_conf[0]) > 1:
        warnings.warn(f'{filename}: {n_conf[0]} configurations, only the current one '
                      f'(number {n_conf[1]}) is read')
    for number, block in enumerate(blocks):
        _check_keywords(number, block)
    apertures = [number for number, block in enumerate(blocks) if APERTURES & set(block)]
    if apertures:
        warnings.warn(f'{filename}: the apertures and obstructions of the surfaces '
                      f'{apertures} are not read')

    first, object_distance = _first_surface(filename, blocks)
    system = OpticalSystem(' '.join(header.get('NAME', [])) or os.path.basename(filename),
                           _pupil_diameter(filename, header, blocks, first, pupil_diameter),
                           wavelength=_wavelength(header), object_distance=object_distance)
    glasses = glasses or {}
    twice = set(glasses) & set(GLASSES)
    if twice:
        raise ValueError(f'glasses {sorted(twice)} are already known: do not give their index')

    names = _names(blocks)
    in_glass = False
    for number in range(first, len(blocks)):
        block, name = blocks[number], names[number]
        kind = _kind(block)
        thickness, radius, conic = _thickness(number, block), _radius(block), _conic(block)
        glass = _glass_name(block)
        before, after = _tilt_decenter(block, 1), _tilt_decenter(block, 2)
        if before:
            system.coord_break(**before)
        if after:                               # the thickness goes after the second break
            after['thickness'], thickness = thickness, 0.0
        if number == len(blocks) - 1:
            if kind != 'STANDARD' or glass is not None:
                raise ValueError(f'surface {number} ({name}): the image must be a standard '
                                 'surface without glass')
            system.image(name, radius=radius, conic=conic)
        elif kind == 'COORDBRK':
            _check_parameters(number, block, last=6)
            dx, dy, tilt_x, tilt_y, tilt_z, order = _parameters(block, 6)
            system.coord_break(dx, dy, tilt_x, tilt_y, tilt_z, order=int(order != 0),
                               thickness=thickness)
        elif kind == 'PARAXIAL':
            # parameter 2 tells how Zemax calculates the OPD, it does not change the rays
            _check_parameters(number, block, last=2)
            if in_glass or glass is not None:
                raise ValueError(f'surface {number} ({name}): paraxial lens inside a glass')
            system.ideal_lens(name, _parameters(block, 1)[0], thickness)
        elif glass == 'MIRROR':
            system.mirror(name, radius, conic, thickness, **_departure(number, block))
        elif glass is not None or in_glass:
            system.lens(name, radius, thickness, _glass(number, name, glass, glasses), conic,
                        **_departure(number, block))
            in_glass = glass is not None
        else:                                   # air on both sides: nothing happens
            departure = _departure(number, block)       # error if the type is not supported
            if np.isfinite(radius) or departure:
                warnings.warn(f'surface {number} ({name}) has no optical effect: read as a '
                              'plane, but in the file it is curved')
            system.plane(name, thickness)
        if after and number < len(blocks) - 1:
            system.coord_break(**after)
    return system


# ---------------------------------------------------------------- text of the file

def _read_text(filename: str) -> list:
    """Lines of the file. Zemax writes UTF-16 or, in some versions, 8-bit text."""
    with open(filename, 'rb') as f:
        data = f.read()
    if data[:2] in (b'\xff\xfe', b'\xfe\xff'):
        text = data.decode('utf-16')
    else:
        try:
            text = data.decode('utf-8-sig')
        except UnicodeDecodeError:
            text = data.decode('latin-1')
    # split only on newlines: splitlines() also breaks on characters allowed in a comment
    lines = text.replace('\r\n', '\n').replace('\r', '\n').split('\n')
    if not any(line.startswith('SURF') for line in lines):
        raise ValueError(f'{filename}: not a .zmx file (save .zos and .zar files as .zmx)')
    return lines


def _split(lines: list):
    """Header {keyword: values} and one dictionary for each surface.

    The lines of a surface are indented. The keywords with several lines become dictionaries:
    PARM and XDAT {number: value}, SCBD {number: values}.
    """
    header, blocks = {}, []
    for line in lines:
        words = line.split()
        if not words:
            continue
        key, values = words[0], words[1:]
        if key == 'SURF' and not line[0].isspace():
            blocks.append({})
        elif not line[0].isspace() or not blocks:
            # keywords can come back after the surfaces (merit function, configurations):
            # the first value is the one of the system
            if key == 'WAVM':
                header.setdefault(key, {}).setdefault(int(values[0]), float(values[1]))
            else:
                header.setdefault(key, values)
        elif key in ('PARM', 'XDAT'):
            blocks[-1].setdefault(key, {})[int(values[0])] = float(values[1])
        elif key == 'SCBD':
            blocks[-1].setdefault(key, {})[int(values[0])] = [float(v) for v in values[1:]]
        else:
            blocks[-1][key] = values
    return header, blocks


def _check_keywords(number: int, block: dict):
    unknown = sorted(set(block) - READ - NO_EFFECT - APERTURES)
    if unknown:
        warnings.warn(f'surface {number}: keywords {unknown} are not known and are ignored: '
                      'check that they do not change the system')
    for step, values in block.get('SCBD', {}).items():
        # step 3 on a coordinate break is a "coordinate return": its result is in PARM and DISZ
        if _kind(block) == 'COORDBRK' and step == 3:
            continue
        if step not in (1, 2) or len(values) != 7 or _kind(block) == 'COORDBRK':
            raise ValueError(f'surface {number}: SCBD (Tilt/Decenter) not understood: '
                             f'{step} {values}')


def _tilt_decenter(block: dict, step: int):
    """Tilt/Decenter properties of a surface, as arguments of coord_break(), or None.

    step 1: before the surface, step 2: after it. The line is
    SCBD step order type dx dy tilt_x tilt_y tilt_z
    where type tells if the values come from another surface (they are already solved).
    """
    values = block.get('SCBD', {}).get(step)
    if values is None or not any(values[2:]):
        return None
    dx, dy, tilt_x, tilt_y, tilt_z = values[2:]
    return dict(dx=dx, dy=dy, tilt_x=tilt_x, tilt_y=tilt_y, tilt_z=tilt_z,
                order=int(values[0] != 0))


# ---------------------------------------------------------------- the whole system

def _first_surface(filename: str, blocks: list):
    """Number of the first surface to read, and distance of the object from it [mm].

    The entrance pupil of OpticalSystem is on the first surface. The planes before the stop do
    nothing to the light: they are left out, so that the first surface is the stop. Pure
    tilts just before the stop are kept: its centre does not move.
    """
    stops = [number for number, block in enumerate(blocks) if 'STOP' in block]
    if len(stops) != 1:
        raise ValueError(f'{filename}: one stop surface is needed, found {len(stops)}')
    stop = stops[0]
    if stop == 0:
        raise ValueError(f'{filename}: the stop cannot be the object')
    if _kind(blocks[stop]) == 'COORDBRK':
        raise ValueError(f'{filename}: the stop cannot be a coordinate break')
    before = _tilt_decenter(blocks[stop], 1)
    if before and (before['dx'] or before['dy']):
        raise ValueError(f'{filename}: the stop (surface {stop}) is decentred by its Tilt/Decenter '
                         'properties. Not supported: put the stop on a plane before it')
    first = stop
    while _is_pure_tilt(blocks[first - 1]):
        first -= 1
    for number, block in enumerate(blocks[1:first], start=1):
        if (_kind(block) != 'STANDARD' or block.get('GLAS')
                or _tilt_decenter(block, 1) or _tilt_decenter(block, 2)):
            raise ValueError(f'{filename}: the stop is surface {stop}, but surface {number} is '
                             'before it and acts on the light or on the axes. The stop must be the '
                             'first one: other cases are not supported yet')
    if first > 1:
        warnings.warn(f'{filename}: the surfaces before the stop (surface {stop}) are left out')
    if blocks[0].get('GLAS') or _kind(blocks[0]) != 'STANDARD':
        raise ValueError(f'{filename}: the object must be a standard surface in air')
    distance = float(blocks[0].get('DISZ', ['INFINITY'])[0].replace('INFINITY', 'inf'))
    return first, distance + sum(_thickness(i, blocks[i]) for i in range(1, first))


def _is_pure_tilt(block: dict) -> bool:
    return (_kind(block) == 'COORDBRK' and not any(_parameters(block, 2))
            and _thickness(0, block) == 0)


def _pupil_diameter(filename: str, header: dict, blocks: list, first: int, given: float) -> float:
    """ENPD: diameter in the file; FLOA: the diameter is that of the stop surface."""
    stop = next(number for number, block in enumerate(blocks) if 'STOP' in block)
    if 'ENPD' in header:
        in_file = float(header['ENPD'][0])
    elif 'FLOA' in header and 'DIAM' in blocks[stop]:
        before = _tilt_decenter(blocks[stop], 1) or {}
        if (before.get('tilt_x') or before.get('tilt_y')
                or any(any(_parameters(block, 4)) for block in blocks[first:stop])):
            raise ValueError(f'{filename}: the diameter of the beam is that of the stop (FLOA), but '
                             'the stop is tilted: the beam would be an ellipse. Not supported')
        in_file = 2 * float(blocks[stop]['DIAM'][0])        # DIAM is the semi-diameter
    else:
        in_file = None
    if in_file is None and given is None:
        raise ValueError(f'{filename}: the file does not give the diameter of the entrance pupil, '
                         'use pupil_diameter')
    if in_file is not None and given is not None:
        raise ValueError(f'{filename}: the file already gives a pupil diameter of {in_file:g} mm, '
                         'do not use pupil_diameter')
    return given if in_file is None else in_file


def _wavelength(header: dict):
    """Primary wavelength [um]."""
    if 'WAVM' not in header:
        return None
    primary = int(header.get('PWAV', ['1'])[0])
    if primary not in header['WAVM']:
        raise ValueError(f'the primary wavelength is number {primary}, but it is not in the file')
    return header['WAVM'][primary]


def _names(blocks: list) -> list:
    comments = [' '.join(block.get('COMM', [])) for block in blocks]
    automatic = [f'S{number}' for number in range(len(blocks))]
    names = []
    for number, comment in enumerate(comments):
        if not comment:
            names.append(automatic[number])
        elif comments.count(comment) > 1 or comment in automatic:
            names.append(f'{comment} S{number}')
        else:
            names.append(comment)
    return names


# ---------------------------------------------------------------- one surface

def _kind(block: dict) -> str:
    return block.get('TYPE', ['STANDARD'])[0]


def _radius(block: dict) -> float:
    curvature = float(block.get('CURV', ['0'])[0])
    return 1 / curvature if curvature != 0 else np.inf


def _conic(block: dict) -> float:
    return float(block.get('CONI', ['0'])[0])


def _thickness(number: int, block: dict) -> float:
    value = block.get('DISZ', ['0'])[0]
    if value == 'INFINITY':
        raise ValueError(f'surface {number}: infinite thickness')
    return float(value)


def _parameters(block: dict, n: int) -> list:
    """The first n parameters, zero if they are not in the file"""
    return [block.get('PARM', {}).get(i, 0.0) for i in range(1, n + 1)]


def _check_parameters(number: int, block: dict, last: int):
    """Error if there are parameters after the number `last`. Parameter 0 does not count"""
    unknown = [i for i, value in block.get('PARM', {}).items() if i > last and value != 0]
    if unknown:
        raise ValueError(f'surface {number}: parameters {unknown} of the type {_kind(block)} are not '
                         'supported')


def _glass_name(block: dict):
    """None in air. A model glass has no name in Zemax: its index and Abbe number make one."""
    values = block.get('GLAS')
    if not values:
        return None
    if values[0] == '___BLANK':                 # GLAS ___BLANK flag flag index abbe ...
        return f'MODEL_{float(values[3]):.6g}_{float(values[4]):.6g}'
    return values[0]


def _glass(number: int, name: str, glass: str, glasses: dict):
    if glass is None or glass in GLASSES:
        return glass
    if glass not in glasses:
        raise ValueError(f'surface {number} ({name}): unknown glass {glass}, give its refractive '
                         f"index with glasses={{'{glass}': n}}")
    return glasses[glass]


def _departure(number: int, block: dict) -> dict:
    """Terms added to the conic, as arguments of mirror() and lens()."""
    kind = _kind(block)
    if kind not in ('STANDARD', 'EVENASPH', 'SZERNSAG', 'XPOLYNOM'):
        raise ValueError(f'surface {number}: surfaces of type {kind} are not supported')
    # parameters 1-8: r^2, r^4, ... r^16
    _check_parameters(number, block, last=8 if kind in ('EVENASPH', 'SZERNSAG') else 0)
    terms = {}
    if kind in ('EVENASPH', 'SZERNSAG'):
        asphere = _parameters(block, 8)
        if any(asphere):
            terms['asphere'] = asphere
    if kind in ('SZERNSAG', 'XPOLYNOM'):
        extra = block.get('XDAT', {})           # 1: number of terms, 2: radius, 3...: terms
        coefficients = [extra.get(i + 2, 0.0) for i in range(1, int(extra.get(1, 0)) + 1)]
        if any(coefficients):
            if kind == 'SZERNSAG':              # Noll order, unit RMS
                terms['zernike'] = {j: c for j, c in enumerate(coefficients, start=1) if c != 0}
                semi_diameter = float(block.get('DIAM', ['0'])[0])
                # parameter 0: 1 to extrapolate the Zernike terms out of their radius
                if semi_diameter > extra.get(2, 0.0) and not block.get('PARM', {}).get(0):
                    warnings.warn(f'surface {number}: it is larger than the normalisation radius of '
                                  'its Zernike terms. Out of it Zemax may ignore them, here they '
                                  'are used everywhere')
            else:
                terms['xy'] = {_xy_powers(i): c for i, c in enumerate(coefficients) if c != 0}
            terms['norm_radius'] = extra.get(2, 0.0)
    return terms


def _xy_powers(index: int) -> tuple:
    """Powers of the term `index` (from 0) of a polynomial: x, y, x^2, xy, y^2, x^3, ..."""
    degree = 1
    while index > degree:                       # there are degree + 1 terms
        index -= degree + 1
        degree += 1
    return degree - index, index
