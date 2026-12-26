"""P3 estimands fixed before its first non-gate session.

Two separately calibrated marginal targets on the same independent calibration
sessions, not a joint confidence claim. The principal propagation is the frozen
IRLS influence covariance including contact priors from design.yaml. Retain
Laplace, fixed development RMS, Euclidean/absolute radii and nominal Gaussian
comparisons. A line is exact in this panel. Its uncertainty is not inferred from
the flight. Conditional validity requires solver acceptance and a positive
definite measured block. Otherwise use all space and REVIEW.

Nominal 90/95. Primary conditional coverage, fallback-inclusive coverage, mean
bounded size and fixed-calibration versus independently re-estimated calibration
intervals. Score tie blocks stay intact. Risk at the greatest attained automatic
fraction not exceeding a target, with no point beyond the maximum. Right-step
AURC on the shared interval. Nominal fixed review band uses the development
absolute predicted distance lower quartile. Nominal sigma band is 1.96. The
unconditional binary policy has one point. No label selects the deployment point.

Dev failures use raw 1.96 uncertainty, sealed failures use CP95. Separately rank
invalid by ID, absolute edge and confident wrong by descending normalized distance
among actual errors with ID ties. Include independent dev-stress and sealed shifts
with domain counts. Absolute-error ranking is repeated within ID. Explanatory
replays keep the observed masks, substitute exact timing, exact calibration,
noise-free centroids, combinations or correct incoming state. Scores cannot feed
back into inference or augmentation. Use zero fallback only as numeric padding.
"""
