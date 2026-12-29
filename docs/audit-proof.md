# How many reviews recover a binary group advantage?

[Study](audit-budget.md) · [Signed estimator](../holdout/audit_budget.py) · [Sign constraint](../holdout/review_signs.py) · [Four and five reviews](../holdout/review_cutoff.py)

## 1. Target and information model

Fix the $n\ge2$ sampled trajectories, including their policy scores. Let
$y_i\in\{0,1\}$ be their hidden trusted outcomes and $s=\sum_i y_i$.
Full verification gives the population-standardized advantages

$$
 A_i=(n y_i-s) f(s),\qquad f(s)=[s(n-s)]^{-1/2}.
$$

Set the whole vector to zero at $s=0,n$. There is no additive stabilizer.
On mixed groups $\sum_i A_i=0$ and $\|A\|_2^2=n$.

A randomized procedure may query at most $b\le n$ labels on **every** group,
adaptively, with finite expected absolute outputs. There is no guaranteed
relationship between the available side information and these arbitrary
labels. In particular an adversary can fix all cheap information before
choosing a label vector. Require zero expected credit on homogeneous
groups. Minimize

$$
 \delta=\max_{0<s<n}\max_{y:\sum y_i=s}
 \frac{\|\mathbb E[\widehat A\mid y]-A(y)\|_2}{\sqrt n}.
$$

Only the review randomness is averaged out. This is conditional bias, not
the root mean square error of one draw. It is a strong requirement even
when some trajectories have identical policy scores. Three nested classes
are of interest.

1. **General** allows signed credit on unreviewed trajectories.
2. **Reviewed only** requires zero on unreviewed rows and a zero sum on
   each draw. Signed weights are allowed.
3. **Sign preserving** additionally requires nonnegative credit on reviewed
   successes and nonpositive credit on reviewed failures.

For a symmetric estimator on a mixed group the conditional mean is a scalar
multiple of $A$. The same factor multiplies the unclipped gradient of this
fixed group. This does not bound relative error after summing gradients that
can cancel, after nonlinear optimization or across an entire learning run.

## 2. Why adaptive selection cannot beat the worst-case bound

Randomly permute the indices before calling any procedure, then undo the
permutation on its outputs. Also average with the procedure on complemented
bits and negate its output. Both transformations preserve the target and
constraints. Convexity of the norm prevents an increase in worst-case bias.
For the general class, projecting onto the zero-sum subspace also cannot
increase error.

Expose the random permutation lazily. Each previously unseen index queried
by the procedure gets a uniform remaining original index, whatever the
previous answers. Repeated queries give no new information. Pad unused
slots to $b$ distinct queries and ignore their answers. Thus the observed
indices in original coordinates form a uniform sample without replacement.
Averaging over internal randomness and order conditional on that sample
and its bits uses no other labels. This yields an equivariant rule. By
symmetry, each observed pass gets one value, each observed failure another,
and every unchecked item gets the same third value. Only the observed pass
count $t$ matters. The conditional mean over samples is constant within each
true label class and zero-sum, hence proportional to $A$.

This argument uses the worst case over all possible bit vectors. A known
relation between labels, certified copies or an informative probabilistic
model changes the problem.

## 3. Exact characterization

Write $m=\lfloor n/2\rfloor$ and $z_s=s(n-s)$. For either of the first two
classes, let $d$ be the number of coefficients below.

| Class | $d$ | First cap with zero worst-case bias |
| --- | ---: | ---: |
| General | $\lceil b/2\rceil$ | $2m-1$ |
| Reviewed only | $\lfloor b/2\rfloor$ | $2m$ |

**Claim.** The minimax error in either class is

$$
 \min_{\deg P<d}\ \max_{1\le s\le m}\left|\sqrt{z_s}P(z_s)-1\right|.
$$

Use just the zero polynomial for $d=0$. A scalar change of variable such
as $(n-2s)^2=n^2-4z_s$ preserves this polynomial space.

### Reviewed only

A zero-sum rule on the sample has the form
$\widehat A_i=(b y_i-t)h_t$ on checked rows, zero elsewhere.
Complement symmetry gives $h_t=h_{b-t}$. Set $h_0=h_b=0$.
There is no nonzero rule with fewer than two checks. Expand the numerator
as the sum of pairwise label differences on the sample. For a particular
pass and failure, both are reviewed with probability
$p_2=b(b-1)/(n(n-1))$. The other $b-2$ items contain a hypergeometric
number $X$ of passes. Thus

$$
 \mathbb E[\widehat A_i\mid y]=(n y_i-s)q(s),\qquad
 q(s)=p_2\mathbb E[h_{1+X}],\quad
 X\sim\mathrm{Hypergeom}(n-2,s-1,b-2).
$$

The expectation of any table on $X$ is a polynomial in $s$ of degree at
most $b-2$, by the counting formula. Conversely the matrix for
$s=1,\ldots,b-1$ is triangular with positive diagonal, so it represents
every polynomial up to that degree. Reflecting $s$ to $n-s$ reflects the
table. The symmetric subspace is therefore exactly the polynomials in
$z_s$ of degree below $\lfloor b/2\rfloor$. The implementation solves
this triangular system. The relative error is $|q(s)/f(s)-1|$.

### General

For $b=0$ no nonzero prediction is needed. Otherwise, an equivariant
zero-sum vector can be generated by subtracting the common unchecked
value, then centering over all $n$ rows. Before centering the checked
passes have value $u_t$ and checked failures have value $-u_{b-t}$.
For $b=n$ use full verification directly.

Conditional on a particular pass being sampled the remaining pass count
is $X\sim\mathrm{Hypergeom}(n-1,s-1,b-1)$. Its expected uncentered value
is $L(s)=(b/n)\mathbb E[u_{1+X}]$. For a failure it is $-L(n-s)$.
After centering we have $q(s)=[L(s)+L(n-s)]/n$. By the same triangular
argument this gives every symmetric polynomial up to degree $b-1$ in
$s$, including any desired $q$ by taking $L=nq/2$. There are
$\lceil b/2\rceil$ terms in $z_s$. This construction can give nonzero
credit to unchecked trajectories even on a homogeneous group, with zero
mean over reviews.

### Exactness, lower bounds and an extra review

There are $m$ distinct positive nodes. Interpolation suffices at $d=m$.
No smaller space can match $z^{-1/2}$ on all nodes. Its derivatives of
every order are nonzero for $z>0$, so repeated Rolle's theorem excludes
such an interpolant. This proves both first-exact caps.

For $d<m$, choose $d+1$ distinct nodes and the divided-difference weights
$w_i=1/\prod_{j\ne i}(z_i-z_j)$. They annihilate every admissible
polynomial, so the error is at least
$|\sum_i w_i f_i|/\sum_i |w_i| f_i$. The largest such bound is sharp.
Indeed the finite linear program's dual maximizes $\sum_i w_i f_i$
under those annihilation constraints and $\sum_i |w_i| f_i\le1$.
Splitting signs into positive and negative variables gives a basic
optimum on at most $d+1$ nodes. Fewer independent nodes cannot annihilate
the Vandermonde columns. On that support the weights are unique up to
scale. The code interpolates the alternating residuals and checks every
node, including the ones outside the support.

With reviewed-only signed credit, even $b$ and $b+1$ have the same
polynomial space. Average the $b$-review estimate over all leave-one-out
subsets of a uniform $b+1$ sample. It has the same expectation. The law
of total variance proves that covariance cannot increase. The same
averaging preserves signs when started with a sign-preserving rule.
With the sign constraint a different rule at $b+1$ may improve the bias too.

## 4. When rewarding failures is forbidden

On a mixed review sample the per-row sign condition is exactly
$h_t\ge0$. Let $R$ map the distinct symmetric coefficients to the
relative scales $q(s)/f(s)$. For each $s=1,\ldots,m$, the contribution
of $t$ before merging the two reflected columns is

$$
 R_{st}=\sqrt{z_s}
 \frac{\binom{s-1}{t-1}\binom{n-s-1}{b-t-1}}{\binom n b}.
$$

Maximize $u$ subject to $u\le Rh\le2-u$, $h\ge0$, $u\ge0$.
The error is $1-u$. The zero rule is always feasible. A dual witness $v$
with $\|v\|_1\le1$ and $R^\top v\le0$ proves that
$\|\mathbf 1-Rh\|_\infty\ge v^\top(\mathbf 1-Rh)\ge\sum_s v_s$.
The supplied weights and witness give matching upper and lower bounds.
The implementation checks both. It can reuse a signed optimum unchanged
if its weights are nonnegative. A separate solver uses all pass counts,
leaves reflected columns separate and conditions on the whole sample
instead of a pass-failure pair.

## 5. Why the thresholds are 18 and 70

For four or five reviews there are just two weights. Write $h_1$ for
the weight when one label is in the minority and $h_2$ for the more
balanced split. Let $a=n-1$, $M=\lfloor n^2/4\rfloor$,
$r=\sqrt{a/M}$ and

$$
 D(z)=\frac{(b-2)(z-a)}{(n-2)(n-3)}.
$$

Condition on having reviewed a fixed successful and a fixed failed
trajectory. The other two or three checks contain both labels with
probability $D(z)$. Consequently $q=p_2[h_1+(h_2-h_1)D(z)]$.
It is a straight line in $z$. A positive constant already gives error
less than one, so an optimum must have $h_1>0$.

For a signed rule the optimal line is a scaled secant of $z^{-1/2}$
through $a,M$. To see why, fix a proposed lower scale $\ell>0$.
Meeting it at both endpoints forces the line to lie above or on
$\ell$ times the secant everywhere between them. This secant already
meets the lower bound everywhere by convexity. It therefore attains
the smallest possible peak. Set the smallest and largest scales to sum
to two. With an interior node the peak is strictly internal, so raising
either endpoint would violate that peak. With just two nodes the
interpolation is exact.

The endpoint ratio fixes

$$
 x_*=\frac{h_2}{h_1}=1+\frac{r-1}{D(M)}.
$$

For $x_*<0$, requiring $h_2\ge0$ makes zero optimal for $h_2$.
With $h_1$ held fixed, the scale at $x=0$ is proportional to
$\sqrt z[1-D(z)]$. This concave function takes its minimum at $a$
because $1-D(M)>r$. Increasing $x$ raises every other node without
raising that minimum. Rescale the remaining $h_1$ to balance the
errors again. For either rule one can compute it directly. Let
$F(z)=\sqrt{z/a}[1+(x-1)D(z)]$ and let $P$ be its largest value on
the discrete grid. Then $h_1=2/[(1+P)p_2\sqrt a]$ and
$\delta=(P-1)/(P+1)$.

The sign reversal occurs exactly when $r<1-D(M)$. For each parity,
$r$ decreases and the right side increases with $k$.

| Group size | $r$ | $D(M)$ |
| --- | --- | --- |
| $2k$ | $\sqrt{2k-1}/k$ | $(b-2)(k-1)/[2(2k-3)]$ |
| $2k+1$ | $\sqrt{2/(k+1)}$ | $(b-2)k/[2(2k-1)]$ |

At four checks, the first even and odd sizes satisfying the inequality
are 18 and 19. At five checks they are 70 and 71. An exact integer test
checks whether $L>W$ and $aL^2<M(L-W)^2$, with $L=(n-2)(n-3)$
and $W=(b-2)(M-a)$. This avoids a floating point sign decision.
When the signed and constrained optima differ, no sign-preserving rule
can attain the smaller bias. The individual reversed weights described
here are for the symmetric optimum.

## 6. Scope

The result is for binary outcomes, a hard limit per group, a fixed target
and arbitrary hidden labels. Changing the loss to variance or expected
utility changes the optimum. A verifier that can reuse results on certified
equivalent histories, a budget that allows occasional fully audited groups
or a temporal rule computable on every log falls outside the lower bound.
Changing the denominator by a group-independent factor only rescales all
credits. An additive epsilon, nonbinary rewards or a different clipping rule
requires a new analysis. No guarantee is made for a downstream optimizer.

The numerical routines use 80-digit decimal intermediates for interpolation
and the sign program, followed by floating-point checks. The general code
limits n to 32 for cost and conditioning. The two-weight formula works
independently at larger sizes. See [verification](audit-budget.md#reproduction).
