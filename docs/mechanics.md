# Construction and shell mechanics

## What the model represents

The computational object is an effective sheet at stitch scale. A pattern specifies how much material is added locally and what it connects to. The solver finds one stationary configuration of that discrete sheet. The yarn view is generated afterward. Effective moduli, junction geometry, boundary conditions and initial placement all influence the solution.

The compiler preserves hook order separately from the loops into which a stitch is worked, following the distinction in [Guo et al., Representing Crochet with Stitch Meshes](https://textiles.cs.cmu.edu/publications/2020-crochet-meshes/). Triangulation adds degrees of freedom at top-edge endpoints. The renderer can resolve two individually addressable outputs of an increase, although their mechanical tile has a shared center triangle.

[CrochetPARADE's layout notes](https://raw.githubusercontent.com/stassev/CrochetPARADE/main/docs/node_layout_documentation_v2.html), [Crocheteer](https://github.com/Oloqq/crocheteer) and [Greer and Mould's graph layout](https://diglib.eg.org/items/f96dda09-9180-4777-a11e-774723b7d2c0) describe alternative representations and layout procedures. The shell makes a different trade-off. It requires a consistently oriented sheet but admits explicit strain, hinge moments, loads and grip reactions. A quasi-static solve avoids the time-step, damping and settling choices associated with [XPBD](https://mmacklin.com/xpbd.pdf). It cannot describe transients. The spline paths in [Topology Based Modelling of Crochet Structures](https://doi.org/10.1177/15280837221139250) suggest a higher-resolution direction for visual geometry and later validation.

## From instructions to rest geometry

Each course replaces a frontier of available top edges. A tile takes $m$ consecutive edges and produces $n$. The original tiles use $(1,1)$, $(1,2)$ and $(2,1)$. For stitch width $w$ and row height $h$, use local bottom vertices $(iw,0)$ and top vertices $(jw+d,q)$ with

$$
d=(m-n)w/2,\qquad q=\sqrt{h^2-d^2}.
$$

Thus shared course segments have length $w$ and both side lengths are $h$. This is a **proposed effective metric**. Increases and decreases are trapezoids, with three triangles meeting the midpoint of the longer side. Ordinary quads use alternating diagonals. The tile angles encode local excess or deficit of material. They need not fit the plane or even match a stress-free global surface. No round radius or target silhouette appears in the energy.

Turned strips reverse the correspondence to the previous course. Joined courses share their first and last vertex. A spiral carries the tip and an extra side across each round marker. Its first new edge begins at the old tip and the new tip connects back to the first vertex of the new frontier. This is one continuous strip without a periodic weld. The foundation fan uses $N$ sectors with sides $h,h,w$ and an extra triangular transition with sides $w,w,h$ for spirals. The pole defect is $2\pi-2N\arcsin(w/(2h))$. This explains why a six-stitch fan with equal pitch is locally flat. The transition is an approximation that can perturb nearby curvature.

`cinch` uses a reversed fan and, for spirals, a triangle across the working side. Two final spiral stitches can close with the triangle alone. All cap and transition faces are labeled. A large cinch can induce large strains. There is no force from a literal drawstring. The compiler accepts more programs than the mesh supports, including an isolated chain or very small ring. The shell requires at least three starting stitches on a ring, at least three active edges in a joined round and at least two in a spiral. It rejects collapsed tiles, bad winding and nonmanifold incidence. Shaping and rings require $h>w/2$, with $h<2w$ for the spiral transition.

## Potential and gradient

All lengths are in metres, forces in newtons and potentials in joules. The parameter values below are demonstration choices.

| Material argument | Default | Meaning |
|---|---:|---|
| `width`, `height` | 0.005 each | Relaxed pitch in m |
| `course_stiffness`, `wale_stiffness` | 80, 45 | Directional membrane stiffnesses in N/m |
| `shear_stiffness` | 16 | Engineering shear stiffness in N/m |
| `bending` | 0.000055 | Effective hinge rigidity in N·m |
| `density` | 0.35 | Mass per reference area in kg/m² |
| `seam_stiffness` | 120 | Per-pair midpoint spring stiffness in N/m |

For each triangle, form a $2\times2$ matrix $D_m$ whose columns are its two reference edges. In world space use the corresponding $3\times2$ matrix $D_s=[x_b-x_a,x_c-x_a]$. The deformation gradient, reference area and Green strain are

$$
F=D_sD_m^{-1},\quad A=|\det D_m|/2,\quad E=(F^TF-I)/2.
$$

The membrane contribution is

$$
U_m=\tfrac12 A\left[k_c E_{11}^2+k_w E_{22}^2+k_s(2E_{12})^2\right].
$$

For the gradient, take the symmetric stress resultant with diagonal entries $k_c E_{11}, k_w E_{22}$ and off-diagonal entry $2k_sE_{12}$. Calling it $S$, the derivative with respect to $D_s$ is $AFS D_m^{-T}$. The two columns accumulate at $b,c$, and their negative sum at $a$. Rigid motions give zero incremental work. There is no fitted Poisson coupling, locking transition, plasticity or intrinsic curl. Green strain gives quartic growth under uniform dilation, while uniform pressure contributes a cubic term.

Green strain alone has bounded cost at collapse. For area ratio $J=\Vert F_1\times F_2\Vert<J_0=0.25$, add $A\max(k_c,k_w)J_0[J-J_0-J_0\log(J/J_0)]$ to the reported stretch energy. This numerical guard is zero with zero slope at activation. Its norm is regularized only at machine scale. It does not guarantee injectivity. Guard activation is a warning and disqualifies affected pressure faces.

By default each interior edge gets an initially flat hinge inspired by [Grinspun et al., Discrete Shells](https://multires-1.cms.caltech.edu/pubs/ds.pdf). With signed dihedral $\theta$, reference length $\ell$ and adjacent reference areas $A_1,A_2$, the convention here is

$$
U_b=\tfrac12 B\frac{3\ell^2}{2(A_1+A_2)}\theta^2 .
$$

The weight is reference length divided by one third of the sum of opposite heights. The moment is the derivative with respect to angle. Differentiating the angle gives gradients along the incident normals at the opposite vertices. The two edge endpoint gradients follow from force and torque balance. Triangulation and the definition of $B$ matter for calibration.

A sewn pair contributes $\tfrac12 k_{\rm seam}\Vert a-b\Vert^2$ for two edge midpoints. Each endpoint receives half its midpoint force. This permits finite gaps and leaves rotations about a line weakly constrained. The seam supplies no closure for pressure. A piece with explicit closure may have uniform pressure $p$ and potential $-pV$ where $V=\sum x_a\cdot(x_b\times x_c)/6$ for the oriented faces, with a translated origin for numerical conditioning. The derivative with respect to $x_a$ uses $x_b\times x_c/6$, with cyclic permutations for the other two vertices. Gravity uses one third of each face's reference mass per vertex. Applied nodal forces contribute $-f\cdot x$.

## Numerical path and interpretation

1. Construct the reference mesh first. Seed the small ring by distributing its angular mismatch, extend the frontier using local co-normals and interpolated attachment coordinates, and add a small seeded normal tilt. A collinear working-side triangle receives a small tip offset. Straight swatches can start in their zero-energy plane. Relax a moving three-course band, up to 140 L-BFGS-B iterations per course. Earlier vertices are released during the global solve.
2. For assemblies, relax the individual parts with zero seam stiffness, then align child and parent anchors with a proper rigid fit. For a point or nearly straight seam, use the local course direction and surface normal to initialize rotation and warn about ambiguity. Explicit poses override this placement. Cycles defer unresolved ties to the joint solve.
3. Optimize free coordinates in units of $w$ and energies in units of $\max(k_c,k_w)w^2$. The analytical gradient is compiled with Numba. Prescribed vertices are eliminated exactly. Loads and seam stiffness ramp through 10%, 40% and 100%. For compressive work on a nearly planar swatch, a small normal perturbation of free vertices helps it leave the unstable flat branch. The perturbation adds no preferred shape to the energy.
4. Independently check the final residual and area ratios. A sweep of triangle bounding boxes narrows candidate pairs for edge and plane clipping. Pressure requires a closed positive-volume component without self-intersections at initialization and the checked load stages. These are discrete checks. The solver can pass through itself between them.

Convergence establishes approximate first-order stationarity only. It does not establish a unique minimum, stability, calibration or feasibility. Re-run sensitive cases with changed seed, diagonal phase, gauge and attachment order. Flat, nearly singular and strongly folded configurations are especially sensitive. The yarn renderer uses spline templates on the solved stitch frames, with separate insertion paths for decreases. Its paths do not certify continuous yarn topology, contact, thickness or yarn consumption.

## Interoperability

[CrochetBench](https://github.com/Peiyu-Georgia-Li/crochetBench) Task D uses CrochetPARADE programs and compiler checks. Its [paper](https://aclanthology.org/2026.acl-long.604.pdf) describes why a single reference program is insufficient. For future comparisons, keep the original project identifier, dialect version and source. Translate a supplied executable program into typed parts, operations and explicit attachment references. For example `ring` followed by `sc6inc` maps to `mr 6`, and subsequent `sc2inc` and `sc2tog` map to `inc` and `dec` when their input order agrees. Explicit markers, skipped positions, arbitrary jumps, custom stitches or partial courses need separate handling. Do not silently drop them or infer a program from prose. Report unsupported translations separately from native errors and retain upstream verification results separately.

This package includes no upstream interpreter, pattern collection or benchmark evaluator. The [CrochetPARADE manual](https://github.com/stassev/CrochetPARADE/blob/main/Manual.md) distinguishes GPLv3 implementation code from its CC BY-NC-SA manual. CrochetBench labels its dataset CC BY-NC 4.0 and its own code MIT. Check individual sources and permissions before redistributing translated patterns.

## Extended stitches and optional loads

The height ratios `hdc_ratio`, `dc_ratio`, `tr_ratio` and `slst_ratio` default to 1.5, 2, 3 and 0.4 times the single-crochet height. These are uncalibrated hypotheses. Width and elastic moduli stay fixed. Per-tile charts retain each stitch's preferred height. At changes of height the neighboring charts can prefer different lengths for their shared side. Both contribute strain and their squared lengths are averaged for the hinge weight. For wider fans, cap the magnitude of the offset **inside the square root** at half a stitch width, retaining the full horizontal offset. This keeps the triangle heights positive at ordinary gauge. Spiral transition triangles and closing caps use the base gauge.

An oval has two parallel bands sharing a central spine with three fan sectors at each end. A fold ties opposite edge midpoints and extends the first half of the rim with an open strip. No material is cut or welded. The two insertion legs share a crown in the renderer. The second layer couples through the springs. Loop-only work replaces the flat hinge angle at each insertion edge by +π/4 for BLO and −π/4 for FLO, multiplied by the course direction. The energy uses the squared difference from this rest angle. Diagnostics keep the actual signed angle in radians. Yarn wraps, slip-stitch crowns and insertion offsets are illustrative.

`Loads(stuffing={"body": V0})` adds compression energy K max(0, V0 − V)² / (2 V0) in joules. The target volume V0 is in m³ and `Material.bulk_modulus` defaults to 500 Pa. Its derivative gives outward pressure only below target volume. The existing cinch, positive-volume and intersection checks apply. Uniform pressure, when supplied, is additional. Sewn open pieces cannot hold fill.

`Loads(contact_distance=d)` adds a frictionless spring penalty k max(0, d − r)² / 2 per unordered pair of vertices at distance r without a shared mesh edge, including pairs on different parts. Distances are in metres, `contact_stiffness` defaults to 80 N/m, and zero distance setting disables contact. A spatial tree finds nearby pairs at each objective evaluation. Exact coincidences have no unique normal and use zero force. This sampled approximation can miss face crossings, can compete with seam springs and does not prevent tunneling. Inspect intersections separately. Both optional penalties ramp with the load stages and default to off.

A constant-width flat strip whose first and last rows are tied in matching order can wrap around a support. When each worked row has a seam at the same side, its seed follows the ordered anchor path, smoothed once with weights (¼, ½, ¼). The strip width initially follows the path's area normal. This changes the initial guess only. Explicit poses override it.

## Sewn assembly conditioning

Before rigid fitting, close folded edges on the affected pieces for up to 400 initialization iterations. If every stitch of a tube rim attaches in pairs to the same set of support stitches, temporary springs bring the two layers together during initialization. The final energy uses only the original constraints. For a folded child, the mean of its vertices estimates the direction of its bulk. This avoids using the curled lip alone.

A single tack connecting two otherwise separate assemblies leaves rotation undetermined. For a fresh unconstrained solve without supplied poses, body forces or contact, the solver can remove this connecting spring and solve the two groups independently. A rigid motion then brings the two anchor midpoints together and places the group centers on opposite sides of the tack. This chooses one orientation and can turn a figure upside down. The final energy, residual and intersections use all springs. No such elimination applies to a cycle or a warm start.

For positive seam stiffness the global solve changes coordinates using a dimensionless sparse metric. Let L be the unweighted mesh edge graph Laplacian and B the seam matrix with coefficients (+½, +½, −½, −½) per pair. The metric is 0.35 L + (seam stiffness / maximum membrane stiffness) BᵀB + 0.0001 I, restricted to free vertices. A symmetric sparse factorization supplies the inverse square root transformation and its adjoint for all three axes. The regularization acts only in optimizer coordinates. It adds no physical spring. L-BFGS-B retains 24 correction pairs in these coordinates. Convergence still uses the maximum absolute free Cartesian force in N.

## Fiberfill chambers

The opt-in fiberfill model combines bulk compression with local resistance to dents. The free volume V₀ is in m³ and the bulk modulus K defaults to 500 Pa. With compression e = max(0, 1 − V/V₀), the potential in joules is K V₀ (e²/2 + e⁴). Bulk pressure is K (e + 4e³). This strengthens the response at high compression. Each chamber is independent.

For an uncinched round piece, each rim stitch must be sewn to one stitch on the same complete support round, in cyclic order or reverse order. Attachments to flat accessories are ignored during that check. A triangle fan spans the opening to the mean of its boundary vertices, including the spiral transition edge. Its center gradient is distributed evenly to that boundary. The cap contributes to volume and fluid pressure work only. It has no mass or membrane stiffness, and is absent from the rendered shell. A cap can bridge a finite seam gap. Inspect gap diagnostics independently. Volume must be positive and the chamber including its cap must be free of self-intersections and collapsed faces at initialization and checked stages. Other parts can still intersect it.

For each round of n ≥ 4 vertices, pair approximately opposite vertices using a shift of floor(n/2), counting each unordered pair once. Let A be the part's reference area, w the stitch width and L₀ = min(4V₀/A, 0.9nw/π). Each chord of length L adds K V₀ max(0, 1 − L/L₀)² / (8N) J for N total chords in that chamber. The derivative gives equal and opposite compression forces, independent of bulk pressure. Exact coincidence has no unique direction and uses zero force. Both terms ramp with the load stages.

The coefficients are uncalibrated. This approximation assumes roughly round sections. It can distort elongated or concave sections and cannot model fiber migration, friction, mass, irreversible compaction or leakage. The older linear `stuffing` option keeps its original behavior.

## Surface clearance

`Loads(surface_distance=d)` enables two-sided frictionless contact within and between parts. For every vertex and triangle without a common vertex, and every unordered pair of edges without shared endpoints, the energy is ½ k max(0, d − r)². Here r is the Euclidean closest distance in metres, including endpoints and boundaries. The coefficient k is `contact_stiffness` (default 80 N/m). Barycentric weights distribute equal and opposite forces. At coincidence use the triangle normal or edge cross product when defined, otherwise zero. Multiple incident features can penalize the same location, so effective stiffness depends on triangulation. Adding vertex contact as well sums both penalties.

A bounding-box sweep finds candidates out to d plus a quarter stitch width. Rebuild when any vertex moves half that padding from its cached position, including line-search trials. Recompute closest points every evaluation. The penalty ramps with the joint load and is off at zero. It can oppose sewing, increase seam gaps and slow convergence. This discrete penalty cannot guarantee separation, untangle existing penetrations or detect every crossing between iterations. Always inspect the final intersection count and residual separately.

## Sewing angle

For a directed seam, t is the unit vector between the first and last parent anchor midpoints, or along the parent top edge for a single anchor. Project the sum of oriented parent triangle area vectors incident to those anchor vertices perpendicular to t and normalize to get n. Similarly project and normalize the vector from the child anchor mean to the mean of all child vertices to get u. The target v = n cos θ + (t × n) sin θ rotates with the parent. The energy in joules is ½ K ‖u − v‖², where K is four times the material bending stiffness times the number of pairs. This uncalibrated spring ramps with the joint load. Its gradient includes changes in both frames. Zero bending disables the torque. A degenerate frame raises a model error.

A single angled seam also seeds the child orientation when automatic placement is available. Poses and warm starts change the seed only. Multiple seams can compete, and twist around the child direction remains free for a point attachment. Point spring elimination is disabled with angle or surface forces. Energy diagnostics include `sewing_angle` and `surface_contact` when enabled. Seam gap forces still measure the midpoint springs alone.
