# Sharp Weyl Derivative Bounds and Realizing Metrics for All High-Order Constant Q-Curvature Equations

Qian Peng and Peiwei Wu  
Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

[Preprint](main.pdf) · [LaTeX source](main.tex) · [Exact arithmetic](verify.py)

## Result

Consider the constant positive $Q_{2N}$-curvature equation on a fixed smooth closed manifold with invertible GJMS operator and strictly positive Green function off the diagonal. Section 1 gives the dimension range and the classification for every integer $N\ge 3$.

At any global maximum of height $m$, set $\mu=m^{-2/(n-2N)}$. The sharp power index $\ell\in\{2,4,6\}$ gives

$$
|\nabla^b W|\le C\mu^{\ell-b},\qquad 0\le b\le\ell.
$$

The first derivative that can remain nonzero at a limiting maximum has order $L=\ell$ or $\ell+1$. In the latter case all the estimates are little-oh, with no universal modulus. For instance, the sixth-order equation in dimension 52 has $\ell=2$ and $L=3$.

Emptiness of the common zero set of the Weyl derivatives through order $j$ forces compactness throughout the class exactly for $j<L$. For each pair one smooth metric on the sphere realizes the optimal rates simultaneously at every global maximum of a single sequence.

## Reproduction

Run the following commands in this directory with Tectonic and Python 3.8 or later.

~~~sh
tectonic main.tex
OMP_NUM_THREADS=1 python3 -IB -W error verify.py
~~~

The program uses only the Python standard library. It derives the seven moment polynomials, checks the projection equations, angular integrals and sixth-order witness, and verifies the sign inequalities over all the order and dimension ranges. Section 10 specifies the arithmetic checks. The geometric reductions, interpolation degree bounds, blow-up analysis and construction of solutions are proved in the paper.

To check the distributed files before rebuilding, run

~~~sh
shasum -a 256 -c SHA256SUMS.txt
~~~
