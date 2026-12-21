# Matrix-Vector Multiply

A row of feature weights turns one observation into a score. A matrix can hold several sets of weights, letting the same observation receive several scores at once. Each row gives one coordinate of the output.

## Read the dimensions as a contract

Suppose the input vector is $x=(2,3,-1)^{\mathsf T}$ and a matrix $A$ has two rows of weights.

$$
A=\begin{pmatrix}1&0&2\\-1&3&1\end{pmatrix}
$$

The first row gives $2+0-2=0$. The second gives $-2+9-1=6$. The result is the vector $y=(0,6)^{\mathsf T}$.

The three columns of $A$ match the three measurements in $x$. The two rows determine the two scores. In general, an $m\times n$ matrix maps $n$ input coordinates to $m$ output coordinates.

## The same result from columns

Each column describes how one input coordinate influences every score. The first coordinate contributes $(2,-2)^{\mathsf T}$, the second contributes $(0,9)^{\mathsf T}$ and the third contributes $(-2,-1)^{\mathsf T}$. Adding those contributions recovers the same output.

This connects matrix-vector multiplication to linear combinations. A vector with a single one and zeros elsewhere selects the corresponding column unchanged.

## Common mistakes to avoid

- **Pairing the input with columns** changes the transformation and may fail on a rectangular matrix.
- **Keeping each weighted term separately** leaves the reduction to one score per row unfinished.
- **Adding a second axis** changes the requested one-dimensional result into a table.