# Deciding which rows qualify

A library sends reminders for overdue books that are still on loan. For each loan, two questions matter. Has the due date passed? Is the book still out? Only a loan that meets both conditions needs a reminder.

## Combining conditions

Suppose paperbacks and hardcovers are eligible, and every book must be overdue. The two formats are alternatives. The date requirement applies to both. A hardcover due tomorrow should fail the date check even though its format qualifies.

Grouping the alternatives makes the rule clear. Without that grouping, one format can accidentally qualify regardless of its due date.

## Checking the boundary

If a reminder goes out after seven days, a book overdue by exactly seven days still waits. A rule of at least seven days includes it. Testing the boundary itself is often more informative than testing a much larger value.

## Unknown values

A missing due date leaves the date comparison unknown. A filter keeps only rows for which the whole condition is true. The due date can decide whether a row qualifies even if the report shows only the borrower and title.