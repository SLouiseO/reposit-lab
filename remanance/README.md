# SERF remanence and coil measurements

Final analysis code, selected raw data, results, figures, and the user-edited 8-slide group-meeting deck for December 2026.

## Contents

```text
code/
  remanence_analysis.py   Allan drift estimate, drift/position fits, blank correction
  coil_analysis.py        Quadratic coil scans, SEM, and coil constants
  thesis_comparison.py    Coil comparison with Table 3.4 of the thesis
  prepare_figures.py      Mass-specific result plots and presentation assets
  annotate_drawing.py     Four measured faces on the Mass 2 drawing
data/
  new/                    December 16 measurements and shared blank scans
  old/                    Mass 1 largest-face measurements
  drift/                  Four long-drift records, 200 Hz, magnetic field in pT
  coil/coil_scans.csv     Bx, By, Bz scans at 4 mA; positions in cm and mm
results/
  remanence/              CSV tables and drift/remanence figures
  coil/                   Curvature, constants, and thesis comparison
  figures/                Mass plots and annotated drawing
assets/                   Drawing, side-view photos, and thesis table image
slides/                   Final 8-slide deck, edited by the user
```

## Measurement and analysis notes

- SERF sampling rate: 200 Hz. Each segment contains at least 10 s of data.
- Segment order: N1, F1, F2, N2, N3, F3, N4, F4.
- Near position: 6.2 mm from the SERF cell center. Far position: another 5 mm away.
- Mass 2 largest, bottom, tip, and smallest faces share the `m2_blank_N` blank group.
- The non-C smallest-face data are intentionally excluded.
- Remanence signal: blank-corrected near-minus-far SERF axial field in pT, not magnetization in A/m or magnetic moment.
- Main fit: segment mean = linear drift + near-position coefficient.
- Segment uncertainty: interpolated overlapping Allan deviation. The position-coefficient SE uses the larger of residual SE and Allan-propagated SE.
- Error bars in the final mass plots: 95% confidence intervals.
- Coil scans: independent quadratic fit for each repeat. Point error bars and curvature uncertainties are SEM = SD / sqrt(n), not SD.
- Coil curvature is reported as `a/I` in `fT mm^-2 mA^-1`, where `B = a*u^2 + b*u + c` and `u` is in mm. The strict second derivative is `2a`.

## Reproduce

Run from this directory:

```bash
python -m pip install -r requirements.txt
python code/remanence_analysis.py
python code/coil_analysis.py
python code/thesis_comparison.py
python code/prepare_figures.py
python code/annotate_drawing.py
```

The scripts overwrite their generated files under `results/`; files under `data/`, `assets/`, and `slides/` are not modified.

The drawing annotation script uses Microsoft YaHei at `C:/Windows/Fonts/msyh.ttc`. Change that font path if running on another operating system.

## Final reference values

- Mass 1, largest / smallest / tip: -13.922515, -15.374129, -22.421339 pT.
- Mass 2, largest / bottom / tip / smallest: -6.017276, -0.141830, -1.616256, +11.618425 pT.
- The Mass 2 bottom-face 95% CI includes zero.
- Normalized curvature, Bx / By / Bz: 11.369048 +/- 0.285466, 10.535714 +/- 0.427854, 17.936508 +/- 2.820812 `fT mm^-2 mA^-1`.
- Coil constants, Bx / By / Bz: 286.5625 +/- 0.157288, 290.4375 +/- 0.295363, 372.916667 +/- 1.543355 pT/mA.

All reported uncertainties for these coil values are SEM.
