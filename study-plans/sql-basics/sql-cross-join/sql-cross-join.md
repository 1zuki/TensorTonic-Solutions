# Every combination of two sets

A café needs a price grid for two drinks, tea and coffee, in three sizes. Each drink needs a row for every size, including combinations that have never sold.

| Drink | Sizes paired with it | Rows |
| --- | --- | --- |
| Tea | Small, medium, large | 3 |
| Coffee | Small, medium, large | 3 |

The grid has six rows. This set of all possible pairs is called the **Cartesian product**. If either list is empty, there are no pairs.

## Why rows can look alike

Suppose the café has two kinds of tea with different product IDs. Both appear as “Tea” on the printed menu. Each still pairs with all three sizes. Hiding the IDs can make two rows look identical without making either pair redundant.

## When a match is required

A join based on equality keeps pairs whose keys match. It can keep none of the pairs, some of them or even all of them. If every drink and every size has the same store ID, matching on that ID alone keeps the entire grid.

The number of pairs grows quickly. A catalog of 500 drinks and 20 sizes produces 10,000 combinations before any filtering.