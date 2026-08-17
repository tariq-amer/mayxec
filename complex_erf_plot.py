#!/usr/bin/env python3
"""3D surface plots of the complex error function erf(z), z = x + iy.

``scipy.special.erf`` accepts complex128 directly, so the surface itself is a
one-liner.  The hard part is that ``|erf(x + iy)|`` grows like ``exp(y**2)``:
over the modest window ``|x|, |y| <= 3`` the modulus already spans 0 to ~1.6e3,
so a linear height axis puts 85% of the surface inside the bottom 1% of the
z-range and every feature near the real axis is flattened to nothing.

The fix is to compress the height with ``asinh``, which is linear near zero -- so the
genuine zero of erf at the origin stays a visible dip, where a plain ``log`` would
send it to ``-inf`` -- and logarithmic far out.  The z ticks are then relabelled in
the original units, so the axis still reads 0, 1, 10, 100, 1000.

That compression is what makes the nine complex zeros of erf inside this window
visible at all; they are marked, and located by Newton rather than by minimising
``|erf|`` (see ``erf_zeros``).  Phase contours are drawn on the floor, where every
level set of ``arg erf`` converges on a zero.  ``--color phase`` additionally paints
the surface by ``arg erf(z)`` on a *cyclic* colormap, so ``-pi`` and ``+pi`` render
identically instead of the colour merely repeating the height.

Usage:
    python complex_erf_plot.py                        # asinh height, zeros marked
    python complex_erf_plot.py --color phase          # colour by arg erf(z)
    python complex_erf_plot.py --scale linear         # reproduce the naive view
    python complex_erf_plot.py --part real --scale linear
    python complex_erf_plot.py --extent 4 --n 400 --out erf.png
"""

from __future__ import annotations

import argparse

import numpy as np
import matplotlib as mpl
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from scipy.special import erf

# Height transforms.  Ticks are placed by pushing round numbers *through* these, so
# no inverse is needed anywhere.
SCALES = {
    "linear": lambda v: v,
    "asinh": np.arcsinh,
    "log": lambda v: np.log10(v + 1.0),
}

PARTS = {
    "abs": (np.abs, r"|\mathrm{erf}(z)|"),
    "real": (np.real, r"\mathrm{Re}\,\mathrm{erf}(z)"),
    "imag": (np.imag, r"\mathrm{Im}\,\mathrm{erf}(z)"),
    "phase": (np.angle, r"\arg\,\mathrm{erf}(z)"),
}


def surface(extent: float = 3.0, n: int = 300):
    """Sample erf on an n-by-n grid of the square |x|, |y| <= extent."""
    axis = np.linspace(-extent, extent, n)
    x, y = np.meshgrid(axis, axis)
    return x, y, erf(x + 1j * y)


def erf_zeros(extent: float = 3.0, tol: float = 1e-11):
    """Zeros of erf inside the square |x|, |y| <= extent.

    Found by Newton from a grid of seeds.  erf is entire with the closed-form
    derivative ``erf'(z) = (2/sqrt(pi)) exp(-z**2)``, so Newton converges to machine
    precision -- unlike minimising ``|erf|`` numerically, which stalls near 1e-8 and
    then cannot be told apart from a genuine near-miss by any fixed threshold.

    The result is closed under the symmetries of erf: it is odd and real on the real
    axis, so ``erf(-z) = -erf(z)`` and ``erf(conj z) = conj(erf z)``, making every
    off-axis zero part of a quadruple ``{z, -z, conj z, -conj z}``.  For
    ``extent = 3`` that is nine zeros -- the origin plus ``+/-1.4506 +/- 1.8809i``
    and ``+/-2.2447 +/- 2.6166i`` -- every one of which a linear height axis
    flattens into invisibility.
    """
    deriv = 2.0 / np.sqrt(np.pi)
    found: list[complex] = []

    axis = np.linspace(-extent, extent, 13)
    with np.errstate(over="ignore", invalid="ignore"):
        for sx in axis:
            for sy in axis:
                z = complex(sx, sy)
                for _ in range(60):
                    d = deriv * np.exp(-z * z)
                    if not np.isfinite(d) or d == 0:
                        break
                    step = erf(z) / d
                    z -= step
                    if abs(z) > 4 * extent + 10:  # wandered off; abandon this seed
                        break
                    if abs(step) < 1e-14:
                        break
                else:
                    continue
                if np.isfinite(z) and abs(erf(z)) < tol:
                    if not any(abs(z - f) < 1e-6 for f in found):
                        found.append(z)

    # Close the set under the symmetries, so an unlucky seed grid cannot drop a
    # conjugate or a negative that must exist.
    closed: list[complex] = []
    for z in found:
        for cand in (z, -z, np.conj(z), -np.conj(z)):
            cand = complex(cand)
            if abs(cand.real) <= extent and abs(cand.imag) <= extent:
                if not any(abs(cand - c) < 1e-6 for c in closed):
                    closed.append(cand)

    # Snap the origin exactly: Newton lands on it as ~1e-17, not 0.
    closed = [0j if abs(z) < 1e-6 else z for z in closed]
    return np.array(sorted(closed, key=lambda z: (round(z.real, 6), round(z.imag, 6))))


def _zticks(height, forward, scale):
    """Ticks at round values in data units, positioned in transformed space."""
    if scale == "linear":
        return None, None
    lo, hi = float(np.nanmin(height)), float(np.nanmax(height))
    # Only 0 and whole decades >= 1.  Sub-unit decades land within a hair of 0 under
    # asinh (asinh(0.1) = 0.0998) and their labels overprint each other.
    decades = np.concatenate([[0.0], 10.0 ** np.arange(0, 8.0)])
    decades = decades[(forward(decades) >= lo) & (forward(decades) <= hi)]
    labels = [("0" if v == 0 else f"{v:g}") for v in decades]
    return forward(decades), labels


def plot(
    part: str = "abs",
    scale: str = "asinh",
    color: str = "height",
    extent: float = 3.0,
    n: int = 300,
    out: str = "erf_surface.png",
    show: bool = False,
    dpi: int = 140,
    mark_zeros: bool = True,
):
    import matplotlib.pyplot as plt

    take, part_tex = PARTS[part]
    forward = SCALES[scale]

    x, y, w = surface(extent, n)
    value = take(w)

    # asinh/log are only meaningful on a non-negative height; signed parts stay linear.
    if scale != "linear" and part in ("real", "imag", "phase"):
        raise SystemExit(
            f"--scale {scale} needs a non-negative height; use --part abs, or --scale linear."
        )
    height = forward(value)

    # Colouring by height is sequential -- except when the height *is* the phase, which
    # is an angle and needs the cyclic map so -pi and +pi render identically.
    if color == "phase" or part == "phase":
        cmap, norm = mpl.colormaps["twilight"], Normalize(-np.pi, np.pi)
        facevalue = np.angle(w)
        cbar_label = r"$\arg\,\mathrm{erf}(z)$"
        cbar_ticks = ([-np.pi, -np.pi / 2, 0.0, np.pi / 2, np.pi],
                      [r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])
    else:
        cmap, norm = mpl.colormaps["viridis"], Normalize(height.min(), height.max())
        facevalue = height
        cbar_label = f"${part_tex}$"
        # Label the ramp in data units, not transformed units: a colourbar reading
        # 1..8 when the surface spans 0..1.6e3 is worse than no colourbar.
        cbar_ticks = _zticks(height, forward, scale)

    fig = plt.figure(figsize=(10, 7.5))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(
        x, y, height,
        facecolors=cmap(norm(facevalue)),
        rstride=1, cstride=1,
        linewidth=0, antialiased=False, shade=False,
    )

    floor = float(np.nanmin(height))

    # Phase contours on the floor: every level set of arg(erf) converges on a zero,
    # so the floor doubles as a map of where the zeros are.
    ax.contour(
        x, y, np.angle(w), levels=12, zdir="z",
        offset=floor, cmap="twilight", linewidths=0.6, alpha=0.65,
    )

    if mark_zeros and part == "abs":
        z0 = erf_zeros(extent)
        ax.scatter(
            z0.real, z0.imag, np.full(z0.shape, floor),
            s=26, facecolors="none", edgecolors="#d1495b", linewidths=1.4,
            depthshade=False, zorder=5, label=f"zeros of erf ({len(z0)} in view)",
        )
        ax.legend(loc="upper left", frameon=False, fontsize=9)

    ax.set_title(f"${part_tex}$   for   $z = x + iy$", pad=14)
    ax.set_xlabel("Re $z$")
    ax.set_ylabel("Im $z$")
    ax.set_zlabel(f"${part_tex}$" + ("" if scale == "linear" else f"  ({scale} scale)"))
    ax.set_zlim(floor, float(np.nanmax(height)))

    ticks, labels = _zticks(height, forward, scale)
    if ticks is not None:
        ax.set_zticks(ticks)
        ax.set_zticklabels(labels)

    ax.view_init(elev=28, azim=-125)
    ax.grid(True, alpha=0.25)

    mappable = ScalarMappable(norm=norm, cmap=cmap)
    mappable.set_array(facevalue)
    cbar = fig.colorbar(mappable, ax=ax, shrink=0.6, aspect=18, pad=0.1)
    cbar.set_label(cbar_label)
    if cbar_ticks[0] is not None:  # (None, None) on a linear scale -- leave the default ticks
        cbar.set_ticks(cbar_ticks[0])
        cbar.set_ticklabels(cbar_ticks[1])

    if out:
        fig.savefig(out, dpi=dpi, bbox_inches="tight")
        print(f"wrote {out}")
    if show:
        plt.show()
    return fig


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--part", choices=sorted(PARTS), default="abs", help="component of erf(z) to raise as height")
    p.add_argument("--scale", choices=sorted(SCALES), default="asinh", help="height compression (default: asinh)")
    p.add_argument("--color", choices=("phase", "height"), default="height", help="what the surface colour encodes")
    p.add_argument("--extent", type=float, default=3.0, help="half-width of the square domain (default: 3)")
    p.add_argument("--n", type=int, default=300, help="grid points per axis (default: 300)")
    p.add_argument("--out", default="erf_surface.png", help="output image path ('' to skip saving)")
    p.add_argument("--show", action="store_true", help="also open an interactive window")
    p.add_argument("--dpi", type=int, default=140)
    p.add_argument("--no-mark-zeros", dest="mark_zeros", action="store_false",
                   help="skip the markers on the complex zeros of erf")
    a = p.parse_args(argv)
    plot(a.part, a.scale, a.color, a.extent, a.n, a.out, a.show, a.dpi, a.mark_zeros)


if __name__ == "__main__":
    main()
