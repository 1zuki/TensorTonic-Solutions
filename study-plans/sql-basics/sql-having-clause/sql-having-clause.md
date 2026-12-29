# Filtering a summary

A music school wants a list of instruments with at least three students enrolled. Each enrollment is a row. A single enrollment tells you which instrument a student chose, but it cannot tell you how many other students chose it.

## Which rows does a condition inspect?

Suppose violin has four enrollments, piano has three and flute has two. The instrument totals are 4, 3 and 2. Applying the minimum to those totals keeps violin and piano. The group exactly at the boundary qualifies too.

A condition on individual enrollments answers a different question. If only beginner classes count and two violin students are advanced, violin now has two eligible enrollments and drops out of the report.

## Which values contribute?

Imagine one piano student has no recorded lesson fee. That student still occupies a place. Excluding the entire enrollment just because its fee is missing would reduce the count to two and remove piano from the list.

The same group can supply a count of students and a total of known fees. A condition on the count determines whether the group appears, while the total describes the group that qualified.