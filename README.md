# mayxec

3D surface plots of the complex error function `erf(z)`, `z = x + iy`.

![erf surface](erf_surface.png)

## Usage

```bash
pip install numpy scipy matplotlib
python complex_erf_plot.py                    # |erf| surface, asinh height, zeros marked
python complex_erf_plot.py --color phase      # colour by arg erf(z) instead of by height
python complex_erf_plot.py --scale linear     # the naive view, for comparison
python complex_erf_plot.py --part real --scale linear
python complex_erf_plot.py --extent 4 --n 400 --out big.png
```

| Flag | Meaning |
| --- | --- |
| `--part {abs,real,imag,phase}` | which component of `erf(z)` becomes the height (default `abs`) |
| `--scale {asinh,log,linear}` | height compression (default `asinh`); `asinh`/`log` require `--part abs` |
| `--color {height,phase}` | what the surface colour encodes (default `height`) |
| `--extent`, `--n` | half-width of the square domain, and grid points per axis |
| `--out`, `--dpi`, `--show` | output image path, resolution, and whether to open a window |
| `--no-mark-zeros` | skip the markers on the complex zeros |

## Why the height axis is compressed

`scipy.special.erf` accepts `complex128` directly, so sampling the surface is a
one-liner — the difficulty is entirely in the display. `|erf(x + iy)|` grows like
`exp(y²)`, so on the modest window `|x|, |y| ≤ 3` the modulus already spans

```
0  ...  1.63e3
```

On a linear height axis the two ridges at `y = ±3` take the whole z-range and
**85% of the surface is squeezed into its bottom 1%**. Everything near the real
axis — where erf is the familiar sigmoid of statistics — flattens to a featureless
plain, and the function's most interesting features disappear entirely.

So two changes:

- **Height** uses `asinh`, which is linear near zero and logarithmic far out. The
  linear-near-zero part matters: `erf` has a genuine zero at the origin, which a
  plain `log` would send to `-inf`. The z ticks are relabelled in the original units,
  so the axis still reads `0, 1, 10, 100, 1000`.
- **Colour** can encode `arg erf(z)` on a *cyclic* colormap (`twilight`), so `-π`
  and `+π` render identically, rather than repeating the information already in the
  height. Phase contours are drawn on the floor either way.

## The zeros

The dimples on the surface are not rendering artifacts — they are the complex zeros
of `erf`, and they are what the linear plot hides. Nine of them lie in `|x|, |y| ≤ 3`:

```
0
±1.450616 ± 1.880943i
±2.244659 ± 2.616575i
```

They are located by Newton iteration rather than by numerically minimising `|erf|`.
`erf` is entire with a closed-form derivative, `erf'(z) = (2/√π)·exp(−z²)`, so Newton
converges to machine precision (residuals ~1e-15); minimising `|erf|` stalls around
1e-8, where a true zero can no longer be distinguished from a near-miss by any fixed
threshold. Because `erf` is odd and real on the real axis, every off-axis zero comes
as a quadruple `{z, −z, conj z, −conj z}`, and the returned set is closed under those
symmetries so an unlucky seed grid cannot drop one.

Each zero sits where the floor's phase contours converge — the two views corroborate
each other.
