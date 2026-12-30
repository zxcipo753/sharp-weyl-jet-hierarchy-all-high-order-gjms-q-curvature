# Sharp Weyl Derivative Bounds and Realizing Metrics for All High-Order Constant Q-Curvature Equations

Qian Peng and Peiwei Wu  
Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

[Zenodo concept DOI](https://doi.org/10.5281/zenodo.25777417) · [Manuscript](main.pdf) · [Manuscript source](main.tex) · [Exact arithmetic](verify.py) · [Citation](CITATION.cff)

## Result

Consider the constant positive $Q_{2N}$-curvature equation on a fixed smooth closed manifold with invertible GJMS operator and strictly positive Green function off the diagonal. Section 1 gives the dimension range and the classification for every integer $N\ge 3$.

For a solution of maximum height $m$, set $\mu=m^{-2/(n-2N)}$. At every global maximum, and uniformly on $\{u\ge\kappa m\}$ for each fixed $0<\kappa<1$, the sharp power index $\ell\in\{2,4,6\}$ gives

$$
|\nabla^b W|\le C\mu^{\ell-b},\qquad 0\le b\le\ell.
$$

The first derivative that can remain nonzero at a limiting maximum has order $L=\ell$ or $\ell+1$. In the latter case all the estimates are little-oh, with no universal modulus. For instance, the sixth-order equation in dimension 52 has $\ell=2$ and $L=3$. In the little-oh cases, Corollary 1.5 gives an additional factor $\mu^{\min(1,(n-2N)/2-\ell-2)}$ for a fixed real analytic metric. This gains one power of $\mu$ except at $(N,n)=(18,53)$, where the gain proved is one half.

Emptiness of the common zero set of the Weyl derivatives through order $j$ forces compactness throughout the class exactly for $j<L$. For each pair one smooth metric on the sphere realizes the optimal rates simultaneously at every global maximum of a single sequence.

On any manifold admitting a metric in this class, Theorem 1.3 realizes every finite order $s\ge L$ at a prescribed point $o$. The examples have unique nondegenerate global maxima and volumes approaching the round value from below. For $1\le r\le s+1$ and $0<\alpha<1$, approximation by these metrics in $C^r$ or $C^{r,\alpha}$ is possible exactly when the Weyl derivatives through order $r-2$ vanish at $o$, with no condition for $r=1$. The approximations can preserve the metric jet through order $r$.

At $D=\ell+2$, Theorem 1.4 characterizes the closure of metrics admitting blow-up at $o$. In addition to vanishing below order $\ell$, the degree-$\ell$ Weyl polynomial must be invariant under translations in some nonzero direction and the dilation form minimized over lower metric terms must be nonpositive. The approximations can preserve the entire metric jet through order $D$. When $L=\ell$ and the minimum is zero, such preservation precludes simultaneous sharp rates, since all odd derivatives below $\ell$ satisfy little-oh bounds at the approaching maxima. The criterion concerns approximation within the operator class and does not imply blow-up on the original metric.

## How the sign tests work

Section 6 derives all seven moments from one beta integral. It completes squares under the axial constraint, proves the signs for $n-2N\ge47$ by integral comparison and explains the sign reversal at $(N,n)=(3,52)$ using two rational thresholds. Section 9 uses quadratic metric coefficients to solve the dilation and all translation equations, including the scalar correction for a prescribed leading term.

The proof for $17\le n-2N\le46$ remains computer-assisted. On each of the 81 order intervals a single vector in scaled coordinates proves negativity, and positive coefficient matrices give the required sums of squares. The original interpolation and pivot calculations remain as separate checks. Section 10 describes how the calculations are compared.

## Reproduction

Run the verifier from this directory with Python 3.8 or later. It uses only the standard library.

~~~sh
OMP_NUM_THREADS=1 python3 -IB -W error verify.py
~~~

The program checks the polynomial matrices, both quartic numerators, the projection equations, the angular integrals and the sixth-order example. It compares all seven cleared polynomials in $v,N^2$ and the two matrix constructions as rational functions of $N$ on every strip. Five direct ambient calculations check all seven moments. A successful run exits with status zero.

The compiled manuscript is included as `main.pdf`. Check the five files listed in the checksum manifest with

~~~sh
shasum -a 256 -c SHA256SUMS.txt
~~~

## Partial Lean 4 formalization

The companion archive for v1.1.1 is `Weyl-lean4-stage1-v111.tar.gz`. The library proves finite beta identities and polynomial degree bounds, the rational quartic signs for $h\ge47$, the reversal at $(N,n)=(3,52)$ and selected algebraic steps for jets. The strip certificates use Python. The geometric identifications, flux estimates and construction of solutions remain outside Lean. None of the 15 numbered results is formalized end to end.

Place the archive next to this directory, then run these commands from the manuscript directory with a fresh destination.

~~~sh
mkdir ../weyl-stage1
tar -xzf ../Weyl-lean4-stage1-v111.tar.gz -C ../weyl-stage1
python3 -IB -W error ../weyl-stage1/verify_bundle.py --source .
~~~

This offline check compares the manuscript, arithmetic program, exported declarations and archived verification records. It does not repeat kernel checking. See `SCOPE.md` inside the archive for the hypotheses and remaining steps for each result.

## Author contributions and use of AI

Qian Peng and Peiwei Wu conceived the research program, shaped the mathematical framework and proof strategy, reviewed and revised the manuscript and the Lean 4 formalization scope, and take responsibility for the content of the paper. AI assistants (Antigravity and Codex) contributed to proof exploration, Lean 4 formalization, verification scripting, and manuscript drafting.
