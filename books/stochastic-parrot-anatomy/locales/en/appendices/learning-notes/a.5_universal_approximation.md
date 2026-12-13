# Appendix A.5 Reading the Universal Approximation Theorem Precisely

Given a curve and a tolerance, how many ReLUs does it take to approximate the curve? A general density theorem proves that an approximation exists. For a one-dimensional Lipschitz function, we can also construct a network from interpolation nodes and bound its error.

## A.5.1 Function Classes and Norms

Let $K\subset\mathbb R^d$ be nonempty and compact, with $d\ge1$. Let $C(K)$ be the Banach space of continuous real-valued functions on $K$ with norm

$$
\|f\|_\infty=\sup_{x\in K}|f(x)|.
$$

For an activation $\sigma:\mathbb R\to\mathbb R$, define the class of finite-width networks with one hidden layer by

$$
\mathcal S_\sigma
=\left\{
x\mapsto c+\sum_{j=1}^m a_j\sigma(w_j^\mathsf Tx+b_j):
m\in\mathbb Z_{\ge0},\
c,a_j,b_j\in\mathbb R,\
w_j\in\mathbb R^d
\right\}.
\tag{A.5.1}
$$

The width $m$ can depend on the target function and tolerance. The biases $b_j$ are important to the theorem.

## A.5.2 Two Versions of the Density Theorem

**Theorem A.5.1 (Cybenko, 1989).** Let $K=[0,1]^d$. If $\sigma$ is continuous and sigmoidal, meaning

$$
\lim_{t\to-\infty}\sigma(t)=0,
\qquad
\lim_{t\to+\infty}\sigma(t)=1,
$$

then $\mathcal S_\sigma$ is dense in $C(K)$ under $\|\cdot\|_\infty$. [Proof in Section A.5.3](#a53-proof-of-cybenkos-theorem)

**Theorem A.5.2 (Leshno et al., continuous-activation case).** If $K\subset\mathbb R^d$ is compact and $\sigma$ is continuous and nonpolynomial, then $\mathcal S_\sigma$ is dense in $C(K)$ under the uniform norm. Conversely, if $K$ has nonempty interior and $\sigma$ is a polynomial, the class fails to be dense.

The nonpolynomial case uses the density theorem as an external result. [Proof by Leshno and colleagues](https://doi.org/10.1016/S0893-6080(05)80131-5)

The polynomial case admits a direct proof. Let $D$ be an upper bound on the degree of the activation polynomial. Adding units only takes more linear combinations within the space of polynomials of degree at most $D$. That space, restricted to $K$, is still finite-dimensional and therefore closed in the uniform norm. If $K$ has interior, it contains a short segment parallel to the first coordinate axis. On that segment, $x\mapsto x_1^{D+1}$ has no representation by a polynomial of degree at most $D$. Hence it lies outside the closure of the space.

The ReLU $\sigma(t)=\max(0,t)$ is continuous and nonpolynomial, so its universality follows from Theorem A.5.2. Cybenko’s theorem assumes a bounded sigmoidal activation. Leshno and colleagues’ paper also handles the more general case of locally bounded, piecewise continuous activations. The continuous case suffices for the main text.

Both theorems imply that for every $f\in C(K)$ and $\epsilon>0$, there exist a finite $m$ and parameters such that

$$
\sup_{x\in K}
\left|f(x)-c-\sum_{j=1}^m
a_j\sigma(w_j^\mathsf Tx+b_j)
\right|<\epsilon.
\tag{A.5.2}
$$

The least $m$ needed for (A.5.2) remains unspecified.

## A.5.3 Proof of Cybenko’s Theorem

Cybenko uses the following discriminatory lemma.

**Lemma A.5.3 (Sigmoidal functions are discriminatory).** Let $\sigma$ satisfy Theorem A.5.1 and let $\mu$ be a finite regular signed Borel measure on $K=[0,1]^d$. If

$$
\int_K\sigma(w^\mathsf Tx+b)\,d\mu(x)=0
\qquad\text{for all }w,b,
\tag{A.5.3}
$$

then $\mu=0$.

**Proof.** A continuous sigmoidal function is bounded on $\mathbb R$. Take $w=0$ in (A.5.3) and choose $b$ with $\sigma(b)\ne0$. It follows that $\mu(K)=0$.

Fix $w\ne0$, $b\in\mathbb R$, and $\varphi\in\mathbb R$. Define

$$
H^+_{w,b}=\{x\in K:w^\mathsf Tx+b>0\},
\qquad
H^0_{w,b}=\{x\in K:w^\mathsf Tx+b=0\}.
$$

For each $\lambda>0$, substitute $(\lambda w,\lambda b+\varphi)$ in (A.5.3). As $\lambda\to\infty$, the integrand converges pointwise to

$$
\mathbf 1_{H^+_{w,b}}(x)
+\sigma(\varphi)\mathbf 1_{H^0_{w,b}}(x).
$$

Since $\sigma$ is bounded and $\mu$ has finite total variation, dominated convergence for the signed measure gives

$$
0=\mu(H^+_{w,b})
+\sigma(\varphi)\mu(H^0_{w,b}).
\tag{A.5.4}
$$

The sigmoidal limits give $\varphi_1,\varphi_2$ with $\sigma(\varphi_1)\ne\sigma(\varphi_2)$. Subtract (A.5.4) at these two values to obtain $\mu(H^0_{w,b})=0$, then substitute to find $\mu(H^+_{w,b})=0$. Thus $\mu$ assigns zero to each open halfspace and its boundary hyperplane.

For fixed $w\ne0$, let $\nu_w$ be the signed pushforward of $\mu$ under $x\mapsto w^\mathsf Tx$. For every $a\in\mathbb R$,

$$
\nu_w((a,\infty))
=\mu\{x:w^\mathsf Tx>a\}=0,
$$

Also $\nu_w(\mathbb R)=\mu(K)=0$. The family $\{B:\nu_w(B)=0\}$ is a Dynkin system. The half-lines $(a,\infty)$ form a $\pi$-system generating the Borel $\sigma$-algebra on $\mathbb R$. By the $\pi$–$\lambda$ theorem, $\nu_w$ vanishes on all Borel sets.

Therefore for each $\xi\in\mathbb R^d$,

$$
\int_K e^{i\xi^\mathsf Tx}\,d\mu(x)=0;
$$

The case $\xi=0$ uses $\mu(K)=0$. The others use $\nu_\xi=0$. The finite linear combinations of $x\mapsto e^{i\xi^\mathsf Tx}$ form an algebra on $K$ that contains the constants, is closed under complex conjugation, and separates points. By the complex Stone–Weierstrass theorem, this algebra is uniformly dense in $C(K;\mathbb C)$. The integration functional is continuous for the uniform norm, so it annihilates all functions in $C(K)$. Uniqueness in the Riesz–Markov representation then gives $\mu=0$. $\square$

**Proof of Theorem A.5.1.** Suppose $\overline{\mathcal S_\sigma}\ne C(K)$. Hahn–Banach separation supplies a nonzero bounded linear functional $L\in C(K)^*$ with $L(g)=0$ for all $g\in\mathcal S_\sigma$. By the Riesz–Markov representation theorem, there is a nonzero finite regular signed Borel measure $\mu$ such that

$$
L(g)=\int_Kg\,d\mu.
$$

In particular, $L$ annihilates every ridge function, so (A.5.3) holds. Lemma A.5.3 gives $\mu=0$, contradicting $L\ne0$. Therefore $\overline{\mathcal S_\sigma}=C(K)$. $\square$

## A.5.4 An Explicit One-Dimensional ReLU Construction

The density proof above leaves the network parameters unspecified. For a one-dimensional ReLU network, we can write them down from interpolation nodes.

Let $A<B$ and $f\in C([A,B])$. Take a grid

$$
A=x_0<x_1<\cdots<x_m=B,
$$

and let $p$ be the piecewise linear interpolant of the points $(x_j,f(x_j))$. The slopes are

$$
s_j=\frac{f(x_j)-f(x_{j-1})}{x_j-x_{j-1}},
\qquad j=1,\ldots,m.
$$

Then for $x\in[A,B]$,

$$
p(x)=f(x_0)+s_1(x-x_0)
+\sum_{j=1}^{m-1}(s_{j+1}-s_j)(x-x_j)_+,
\tag{A.5.5}
$$

where $(u)_+=\max(0,u)$. To the right of each node, the new ReLU term changes the slope from $s_j$ to $s_{j+1}$. Equation (A.5.5) equals $f(x_0)$ at $x_0$, so it gives the interpolant. Write the linear part using $x=(x)_+-(-x)_+$ and absorb the constant into the output bias. This realizes (A.5.5) as a ReLU network with one hidden layer.

Write $h=\max_j(x_j-x_{j-1})$ for the grid width and let its modulus of continuity be

$$
\omega_f(h)=\sup_{\substack{x,y\in[A,B]\\|x-y|\le h}}|f(x)-f(y)|.
$$

For $x\in[x_{j-1},x_j]$, $p(x)$ is a convex combination of the two endpoint values. Therefore

$$
|f(x)-p(x)|\le\omega_f(h).
$$

Uniform continuity on the compact interval gives $\omega_f(h)\to0$ as $h\to0$. This proves uniform approximation of continuous functions by one-dimensional ReLU networks.

If $f$ is also $L_f$-Lipschitz, write $x=(1-t)x_{j-1}+tx_j$ for $t\in[0,1]$. The two endpoint errors are bounded by $L_f t(x_j-x_{j-1})$ and $L_f(1-t)(x_j-x_{j-1})$, respectively. Combining them with the interpolation weights gives $|f(x)-p(x)|\le2L_ft(1-t)(x_j-x_{j-1})\le L_f h/2$. With $m$ equally spaced intervals the error is at most $L_f(B-A)/(2m)$. The representation above uses at most $m+1$ ReLU hidden units.

<img src="../../../../vol-01/chapter_02/images/universal_approximation_bump.png" width="80%" alt="A compactly supported trapezoidal profile formed by combining four ReLU hinges" />

The four ReLU hinges in the figure form a trapezoid. This is a concrete example of building a piecewise linear function from slope increments in (A.5.5). The discriminatory lemma and the density argument establish the multidimensional result.

## A.5.5 Limits and Counterexamples

1. **The domain and norm matter.** Uniform approximation on a compact set gives a guarantee on that set. A guarantee under the same error on all of $\mathbb R^d$, or one for derivatives or probability distributions, would need its own proof.
2. **Biases matter.** With neither hidden biases nor an output bias, a ReLU network has $g(0)=0$ and $g(\alpha x)=\alpha g(x)$ for $\alpha\ge0$. On a compact set containing the origin, the uniform error for the constant function $1$ is at least $1$.
3. **The one-dimensional construction does not extend by adding coordinates.** A sum $\sum_i g_i(x_i)$ cannot represent general interactions between variables. The multidimensional result uses a density theorem for the ridge functions $\sigma(w^\mathsf Tx+b)$.
4. **Existence leaves the learning problem open.** Finding parameters with SGD and controlling sample requirements under noise are separate problems. Rates of approximation require more specific assumptions on smoothness, compositional structure, or spectra.

## A.5.6 Sources

- Cybenko, [*Approximation by Superpositions of a Sigmoidal Function*](https://doi.org/10.1007/BF02551274), 1989.
- Hornik, [*Approximation Capabilities of Multilayer Feedforward Networks*](https://doi.org/10.1016/0893-6080(91)90009-T), 1991.
- Leshno et al., [*Multilayer Feedforward Networks with a Nonpolynomial Activation Function Can Approximate Any Function*](https://doi.org/10.1016/S0893-6080(05)80131-5), 1993.
