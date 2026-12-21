# Vector Norms

A norm measures the size of a vector. For a vector of prediction errors, size might mean total error, overall Euclidean length or the worst individual error. Those questions lead to three different norms.

## Three readings of one error vector

Suppose $v=(-3,0,4)$. The negative entry records a prediction below its target. Its size still matters when measuring error.

| Norm | Measurement | Result |
| --- | --- | --- |
| $L_1$ | Sum of absolute values | 7 |
| $L_2$ | Square root of the sum of squares | 5 |
| $L_\infty$ | Largest absolute value | 4 |

The Euclidean length follows from $\sqrt{9+0+16}=5$. The infinity norm looks only at the largest magnitude. A vector with a single nonzero entry has the same value under all three norms.

## Concentrated and distributed errors

Compare $(4,0)$ with $(2,2)$. Both have an $L_1$ norm of 4. The first has a worst error of 4 and the second has a worst error of 2. Their Euclidean lengths are 4 and $\sqrt{8}$ respectively.

This explains why the choice matters in modelling. With the same total absolute error, concentrating it in one coordinate increases the Euclidean norm. A maximum-error limit focuses directly on the worst coordinate.

## A useful check

For any finite vector, these three measurements satisfy

$$
\lVert v\rVert_\infty\le\lVert v\rVert_2\le\lVert v\rVert_1.
$$

The first inequality follows because the sum of squares includes the largest square. The second follows because squaring the sum of absolute values adds nonnegative cross terms.

## Common mistakes to avoid

- **Using the largest signed entry** misses large negative errors.
- **Averaging the magnitudes** gives a different quantity whose value depends on vector length.
- **Sorting the measurements** loses the requested order of total, Euclidean and maximum magnitude.