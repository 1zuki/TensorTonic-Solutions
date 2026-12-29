# Taking a page of results

A podcast app displays three episodes per page, newest first. The order determines what “page two” means. Without an ordering rule, the database can return different episodes on different visits.

## Counting positions

Imagine seven episodes in order, labeled A through G. The first page shows A, B and C. The second skips those three and shows D, E and F. The last page has only G.

The **offset** is the number of rows already passed. The **limit** is the most rows the page can hold. An offset of zero starts at the first row. An offset beyond the end leaves an empty page.

## Ties near the edge

Suppose C and D have the same release time. They still occupy two positions. If release time is the only ordering rule, either episode could land on page one. A unique episode number can settle the tie when stable pages matter.

Even a stable order can shift when a new episode arrives at the front of the list. Page boundaries describe positions in the current results.