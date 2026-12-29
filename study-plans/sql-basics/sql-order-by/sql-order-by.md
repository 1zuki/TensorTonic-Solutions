# Ordering rows and resolving ties

A race report lists runners from the shortest finish time to the longest. Times alone cannot decide the order of two runners who both finished in 52 seconds. A **secondary key** supplies another comparison for those runners.

## When the second key matters

| Runner | Time |
| --- | --- |
| Noor | 52 |
| Zoe | 49 |
| Ana | 52 |

Zoe finishes first because 49 is the smallest time. If tied runners appear alphabetically, Ana comes before Noor. Sorting all three names alphabetically would move Zoe away from first place.

Each key has its own direction. For a high jump, the greatest height would come first, while the names of athletes with equal heights could still run from A to Z.

## Missing values and complete ties

In DuckDB’s default ordering, missing values come last in either direction. A tie on every requested key leaves the relative order of those rows open. A report that needs the same order on every visit needs one more distinguishing value, such as a registration number.