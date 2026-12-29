# Counting several outcomes in one group

A warehouse records whether each package arrived early, on time or late. The report needs one row per route with a separate count for each outcome. Filtering the log to late packages would lose the other outcomes and hide routes that had no delays.

## Following one route

| Package | Outcome | Late |
| --- | --- | --- |
| A | On time | 0 |
| B | Late | 1 |
| C | On time | 0 |

Across the three packages, the early total is zero, the on-time total is two and the late total is one. The route remains visible even in the column where nothing qualified.

## Checking the totals

Each package has exactly one outcome, so these counts add up to three. That check depends on the categories being mutually exclusive and complete. If a second report counts heavy packages and late packages, a single package can contribute to both.

A recorded zero still counts as a known value. Counting how many entries are present in the late column would give three, even though only one entry marks a delay.