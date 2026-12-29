# Counting different values

A reading log records every visit to a book. A reader opens Atlas three times and Orbit once. Four visits took place, but the reader opened only two different books.

## What makes two records the same?

The answer depends on which information matters. Atlas in print and Atlas in audio share a title. If the report distinguishes formats as well as titles, those records represent two different combinations.

A count of different titles ignores how many times each title occurs. Adding the number of visits would answer a different question about activity.

## Where the count starts over

Suppose Kim reads Atlas twice and Lee reads Atlas and Orbit. Kim has one distinct title and Lee has two. Atlas contributes to both readers because the question is asked separately for each person.

## Missing titles

A visit with a missing title still belongs to the reader. It supplies no known title to count. A reader with only unnamed visits therefore has zero known titles. A list of distinct values can display a single NULL entry, even though a count of distinct known values excludes it.