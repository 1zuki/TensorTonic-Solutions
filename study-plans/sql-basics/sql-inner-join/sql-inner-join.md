# Matching rows across tables

A library records each loan with a book ID. The title lives in a separate catalog. An **inner join** lets the report show the title beside each loan by matching the book ID in both tables.

## Which rows appear?

Suppose two loans refer to book 12 and one refers to book 30. The catalog contains one entry for book 12 and none for book 30. The report has **two rows**. Both loans for book 12 have a match, even though they share a title. The loan for book 30 has none.

Each matching pair contributes a row. If the catalog accidentally contains two entries for book 12, each of those two loans now matches twice. Four rows appear, which is a reason to check whether a lookup key is unique.

## What counts as a match?

With an equality condition, a missing ID cannot establish a match, even against another missing ID. A missing title is different. If the IDs match, the row still appears with an unknown title.

The matching rule describes the result. A database can build a lookup table keyed by book ID and check each loan against it, without scanning the whole catalog for every loan.