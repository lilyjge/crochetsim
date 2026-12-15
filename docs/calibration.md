# Calibration and validation on real samples

This is a proposed experimental protocol. No real samples have been measured for this release. The defaults exercise the model and should be replaced by measured values before making quantitative comparisons.

[Storck and colleagues](https://doi.org/10.1177/15589250231203381) report direction-dependent behavior and variation with crocheter in hand-crocheted fabrics. [Singal et al.](https://www.nature.com/articles/s41467-024-46498-z) demonstrate how knit topology affects mechanical response, while [Niu et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC11848304/) demonstrate a shell reduction for knitted swatches. These motivate the measurements below. Knit coefficients are not transferable calibration data for crochet.

## 1. Record the fabrication conditions

- Start with one yarn lot, hook, stitch method and maker. Record fiber, linear density, twist, hook size, yarn-over versus yarn-under, working tension method, stabilizing or blocking treatment, sample mass, conditioning time, humidity and temperature. Photograph both faces beside a scale. Record the executable pattern and any deviations during fabrication.
- Make at least three independent rectangular SC swatches per test condition. Start around 24 usable stitches and 24 worked rows. Mark course and wale directions, the starting corner, several interior loop centers and the future grip lines. Use separate specimens for destructive loading. Keep a second maker or a new lot for a transfer check.
- Condition specimens together, for example for 24 hours after washing and drying. Measure after the same rest interval following each load cycle. Estimate measurement repeatability from duplicate readings. Decide which loads and constructions are held out before fitting.

## 2. Estimate geometry and mass

Measure several interior spans of at least ten stitch intervals and ten row intervals. Divide length by number of intervals, not the number of marked endpoints. Record means and variation as `width` and `height` in metres. Weigh trimmed specimens without tools or tails and divide by relaxed area for `density` in kg/m². Repeat gauge measurements on a straight spiral tube, since turned and unturned SC may have different gauge. Use separate parameter records if warranted. One simulation currently uses one material throughout.

A measured gauge and gravity alone cannot identify all stiffnesses. Uniform scaling of every stiffness leaves the unloaded minimizer unchanged. Use independently measured forces and masses.

## 3. Separate the mechanical tests

| Experiment | Measurements | Fit or check |
|---|---|---|
| Strip extension in each direction | Initial grip separation $L$, transverse width $b$, signed extension, force, lateral motion and slip | `course_stiffness` and `wale_stiffness` |
| Picture-frame shear or constrained bias extension | Corner or grip motion, in-plane angle change and resultant forces | `shear_stiffness`, after fitting axial terms |
| Gravity cantilever along both directions | Clamp depth, overhang, tip displacement and side-view centerline at several lengths | `bending` using measured density |
| Joined strips with known sewing pitch | Local seam opening and transmitted force per tie | `seam_stiffness` after calibrating both strips |

Use a load cell or known masses with an appropriate resolution and document uncertainty. Apply a small, recorded preload to take up slack. Start with small strain steps such as 1%, 2% and 4%, then unload. Record at a fixed dwell time. Repeat at least three cycles, preserving the first cycle. Keep loading and unloading curves separate. Treat curling, grip slip, creep, visible yarn rearrangement or strong hysteresis as model limitations.

For an initial estimate at small extension use $k\simeq(F/b)/(\Delta L/L)$ in N/m. For a homogeneous axial stretch $\lambda$, this model predicts $F/b=k\lambda(\lambda^2-1)/2$. Use the same boundary conditions on the actual mesh to refine the estimate. Reproduce finite grips with multiple vertex columns, as a single line can rotate. Match the test's freedom to contract laterally, or account for the fully prescribed grip coordinates. The model has no independent Poisson coefficient.

Use measured grip positions for bias tests and compare simulated reactions to the held loads. Bias extension mixes shear, stretch and rotation. For cantilevers fit the full profile as well as the tip and gravity direction. Report the residual directional discrepancy of the single bending coefficient. Estimate seam stiffness from small-gap slopes only where contact and slack are negligible.

## 4. Validate on unseen constructions

1. Freeze the material record, code version, units, gauge method and solver settings. Withhold at least one extension, overhang and swatch size per direction. Compare signed force, work, centerline error and lateral motion in physical units.
2. Crochet the disk, ruffle, bowl, tube, closed piece and asymmetric example without readjusting the fit. Mark round starts and attachment locations. Record several views with scale and fixed camera pose, or reconstruct a surface. Match gravity, orientation and supports. The engine has no table contact, so prefer a supported or suspended configuration whose constraints can be reproduced.
3. Align measured and simulated landmarks by a proper rigid transform. Preserve scale. Report principal dimensions, opening diameters, axial profile, curvature or wrinkle pattern, landmark RMS error and silhouette mismatch. Report volume only for a closed, nonintersecting surface. For multiple plausible buckling branches, compare the range across repeated makes and solver seeds.
4. Validate attachments with a small pull test and close-up gap measurements. Flag penetrations, grip failures and ambiguous stitch matches independently. Pressure tests require a known pressure difference, for instance a separately characterized compliant bladder. Record any bladder stiffness or friction. A mass of stuffing does not define a pressure.
5. Report all attempts, including semantic errors, solver failures, crossings, fabrication deviations and unsuccessful measurements. Compare held-out errors against repeat-to-repeat spread and a tolerance chosen for the intended experiment in advance. If the spread or model discrepancy is large, narrow the claimed use. Revalidate after changing yarn, hook, maker, stitch technique, seam type or model law.

Keep the source, measurement tables, camera calibration, applied motion and raw force curves together. This makes it possible to distinguish a semantic mismatch from a changed gauge or an inadequate constitutive law.
