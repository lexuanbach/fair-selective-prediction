"""fsp -- Fairness-constrained selective prediction via group-conditional
conformal thresholds.

A global abstention threshold (Chow's rule) controls only the *marginal*
selective risk; it can drive a disadvantaged group's error among accepted
predictions well above the target. This library calibrates a *per-group*
acceptance threshold so that every group's accepted-prediction risk is held
below a target level alpha with finite-sample, distribution-free guarantees
(split-conformal / Learn-then-Test with a Bonferroni correction across groups),
and measures the coverage cost.

Modules
-------
data   : Adult (OpenML) loader + a controlled synthetic generator with groups of
         differing score quality.
core   : confidence scores, global vs group-conditional conformal threshold
         calibration, and selective-prediction metrics.
stats  : bootstrap confidence intervals.
plots  : risk-coverage and per-group risk figures.
"""

__version__ = "0.1.0"
