# Choosing columns for a report

A cinema records the film, screen, ticket price and number of tickets for each booking. The box office wants a shorter report showing the film and the amount paid. Each row still represents one booking, even though the report shows fewer details.

## What changes within a row?

A result column can carry an existing value or a value calculated from that row. For a booking of three tickets at 8 each, the amount is 24. A second booking of two tickets at 8 contributes a separate row showing 16.

An **alias** gives a result column a name that makes sense to the reader. Calling the calculated column “amount paid” leaves the original booking records unchanged.

## What if a value is missing?

A free ticket has a known price of zero. If the price was never recorded, the amount paid is unknown, even when the number of tickets is known. SQL represents that missing value as **NULL**.

Two bookings can look identical once the booking IDs are left out. Both still belong in the report unless the task explicitly asks for unique results.

## Reading a finished report

A useful way to reason about a simple report is to ask which rows qualify, which values appear for each row, how those rows are ordered and which part of the list is shown. Taking the first five bookings before sorting them could miss the five largest bookings in the full set.