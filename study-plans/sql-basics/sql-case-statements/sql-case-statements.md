# CASE expressions

A warehouse uses a parcel's weight to choose a handling label. A CASE expression evaluates rules for each row and returns a single value. The parcel stays in the result even if its label changes.

## The first match wins

Suppose a parcel weighing at least 20 kg needs a trolley, a parcel weighing at least 5 kg needs two hands, and lighter parcels can go in a tote.

| Weight | At least 20 kg | At least 5 kg | Handling |
| --- | --- | --- | --- |
| 23 kg | Yes | Yes | Trolley |
| 20 kg | Yes | Yes | Trolley |
| 5 kg | No | Yes | Two hands |
| 3 kg | No | No | Tote |

The 23 kg parcel meets both conditions. If the lighter threshold comes first, it gets the two-hand label and the trolley rule never gets a chance. The boundary rows show why the word “at least” matters.

## Matching categories

A simple CASE compares one value with fixed alternatives, such as a shipping code. A searched CASE evaluates conditions, which can use ranges or combine several checks. Two codes can lead to the same label, and a parcel can have both a handling label and a separate destination label.

## Missing values

A missing weight makes both comparisons unknown. Only a true condition selects a branch. A fallback intended for light parcels could therefore send an unweighed parcel to the tote. When missing information needs its own label, treat it separately. Without a fallback, an unmatched row receives NULL.

## Sorting the labels

Alphabetical order would put Tote before Trolley. If the warehouse handles heavy parcels first, assign each handling category a priority for sorting. The priority can control the order without appearing in the displayed columns. A second ordering rule decides which parcel comes first within a category.