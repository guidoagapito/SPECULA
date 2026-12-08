"""
Figure: why a plant-inverse controller looks good to the WFS but not to the
science camera, with a 1.5-frame loop delay.

Assumptions: disturbance phi constant within a frame; the DM holds each command
(zero-order hold, no dynamics) from 1.5 frames after the end of the frame it was
computed from; no control penalty.

(a) Each command is on the DM for half of two frames; the WFS sees the mean DM
    over the frame, d = (c[k-1] + c[k]) / 2. Commands here are the optimal ones,
    c[k] = (phi[k+1] + phi[k+2]) / 2, with a perfect prediction.
(b) Alternating commands: d = 0, the WFS sees no residual, while the time-averaged
    residual seen by the science camera is (c[k] - c[k-1])^2 / 4.
(c) The plant (1 + z^-1) / 2 has a zero at Nyquist; the plant inverse
    (1 + beta) z / (z + beta) has a pole at -beta and a gain (1 + beta) / (1 - beta)
    there, i.e. it amplifies the oscillation that the WFS does not see.

Output: docs/_static/control/fractional_delay_ripple.png
Run:    python docs/scripts/fractional_delay_ripple.py
"""
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, GRAY, INK = '#257de0', '#f47230', '#00b894', '#666666', '#191919'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': GRAY, 'axes.labelcolor': INK,
                     'xtick.color': GRAY, 'ytick.color': GRAY, 'axes.spines.top': False,
                     'axes.spines.right': False})

def dm_shape(c, n_frames):
    """DM is c[k] from t = k + 1.5 to k + 2.5 (ZOH, 1.5-frame delay): times/values of a step plot."""
    t, v = [0.0], [0.0]
    for k in range(len(c)):
        t0 = k + 1.5
        if t0 >= n_frames:
            break
        t.append(t0); v.append(c[k])
    t.append(n_frames); v.append(v[-1])
    return np.array(t), np.array(v)

fig, axs = plt.subplots(3, 1, figsize=(8, 9.5))
nf = 6

# (a) one command per half-frame window: what the WFS and the science camera see
ax = axs[0]
phi = np.array([0.0, 1.0, 1.6, 1.2, 0.4, 0.8, 1.0, 1.0])
c = np.array([(phi[k + 1] + phi[k + 2]) / 2 for k in range(nf)])     # optimal: mean over the time c[k] is applied
t, v = dm_shape(c, nf)
ax.step(np.arange(nf + 1), np.append(phi[:nf], phi[nf - 1]), where='post', color=GRAY, ls='--', lw=2, label='turbulence φ (constant in a frame)')
ax.step(t, v, where='post', color=BLUE, lw=2, label='DM shape')
for j in range(2, nf):
    d = 0.5 * c[j - 2] + 0.5 * c[j - 1]
    ax.hlines(d, j, j + 1, color=ORANGE, lw=2, label='mean DM over the frame = d (what the WFS sees)' if j == 2 else None)
    ax.axvline(j, color='#dddddd', lw=1, zorder=0)
ax.annotate('c[2] on the DM:\n2nd half of frame 3 +\n1st half of frame 4', xy=(4.0, c[2]), xytext=(4.6, 1.75),
            arrowprops=dict(arrowstyle='->', color=GRAY), color=INK, fontsize=9)
ax.set_xlim(0, nf); ax.set_xticks(np.arange(nf) + 0.5); ax.set_xticklabels([f'frame {j}' for j in range(nf)])
ax.set_title('(a) Each command is on the DM for half of two frames', loc='left', color=INK)
ax.legend(loc='lower right', frameon=False, fontsize=8.5)

# (b) alternating command: invisible to the WFS, not to the science camera
ax = axs[1]
a = 1.0
c = a * (-1.0) ** np.arange(nf)
t, v = dm_shape(c, nf)
ax.axhline(0, color=GRAY, ls='--', lw=2, label='turbulence φ = 0')
ax.step(t, v, where='post', color=BLUE, lw=2, label='DM shape (commands +a, −a, +a, ...)')
ax.hlines(0.04, 2, nf, color=ORANGE, lw=2.5, label='mean DM over each frame = 0: the WFS sees no residual')
for j in range(2, nf):
    ax.axvline(j, color='#dddddd', lw=1, zorder=0)
ax.text(2.1, -1.55, 'science camera: residual ±a all the time → variance a² = ¼ (c[k] − c[k−1])²', color=INK, fontsize=9)
ax.set_xlim(0, nf); ax.set_ylim(-1.8, 2.9); ax.set_xticks(np.arange(nf) + 0.5)
ax.set_xticklabels([f'frame {j}' for j in range(nf)])
ax.set_title('(b) The worst case: the DM oscillates, the WFS sees nothing', loc='left', color=INK)
ax.legend(loc='upper right', frameon=False, fontsize=8.5)

# (c) frequency responses: the plant zero at Nyquist and the inverse pole near it
ax = axs[2]
f = np.linspace(0, 0.5, 1000)               # frequency in units of the frame rate
z = np.exp(2j * np.pi * f)
plant = np.abs(0.5 * (1 + 1 / z))           # d / c, without the pure delay
for beta, col in ((0.99, ORANGE), (0.9, AQUA)):
    inv = np.abs((1 + beta) * z / (z + beta))
    ax.semilogy(f, inv, color=col, lw=2, label=f'plant inverse (1+β)z/(z+β), β = {beta}')
ax.semilogy(f, np.maximum(plant, 1e-3), color=BLUE, lw=2, label='plant ½(1 + z⁻¹): zero at Nyquist')
ax.axvline(0.5, color='#dddddd', lw=1, zorder=0)
ax.text(0.425, 210, 'gain 199', color=INK, fontsize=9)
ax.set_xlabel('frequency / frame rate'); ax.set_ylabel('gain')
ax.set_xlim(0, 0.5); ax.set_ylim(1e-3, 600)
ax.set_title('(c) The inverse amplifies what the plant hides', loc='left', color=INK)
ax.legend(loc='upper left', frameon=False, fontsize=8.5)

fig.tight_layout()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '_static', 'control',
                   'fractional_delay_ripple.png')
fig.savefig(out, dpi=130)
