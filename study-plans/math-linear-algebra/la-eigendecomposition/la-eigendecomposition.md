# Eigendecomposition

Most vectors change direction when a square matrix acts on them. An eigenvector lies on a line that the transformation maps back into itself. Its eigenvalue tells you how the coordinate along that line changes.

## A sign carries information

For a nonzero vector $v$ and scalar $\lambda$, the defining relation is

$$
Av=\lambda v.
$$

Consider a diagonal matrix with entries $-4$ and $2$. A step along the first axis becomes four steps in the opposite direction. A step along the second becomes two steps in the original direction. After two applications, those factors become 16 and 4.

This explains why **magnitude** matters when comparing growth. The eigenvalue $-4$ comes first under that ordering, and its minus sign still describes a reversal. A zero eigenvalue means the corresponding direction collapses to zero.

## How the pairs fit together

With distinct real eigenvalues, the eigenvectors of an $n$ by $n$ matrix form a basis. Placing them in the columns of $V$ and their matching eigenvalues on the diagonal of $\Lambda$ gives

$$
AV=V\Lambda.
$$

Each column of this equation is one eigenvector relation. In the eigenvector basis, applying the matrix simply scales each coordinate by its own eigenvalue.

An eigenvector can be rescaled by any nonzero factor. Unit length removes the scale ambiguity, although $v$ and $-v$ still describe the same line.

## When directions are perpendicular

A real symmetric matrix has an orthonormal eigenbasis. Directions belonging to distinct eigenvalues are perpendicular, and an orthonormal basis can be chosen inside any repeated eigenspace. For a general matrix, even distinct real eigenvalues do not guarantee perpendicular eigenvectors.

## Common mistakes to avoid

- **Dropping the sign after ordering.** Absolute values determine priority while the signed values determine the transformation.
- **Moving an eigenvalue alone.** Its eigenvector must travel with it for the column equation to hold.