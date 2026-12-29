# Counting records and averaging measurements

A clinic records four visits. The recorded waiting times are 0, 6 and 12 minutes, and one visit has no recorded waiting time. The clinic can report both attendance and waiting time, but those measures use different counts.

## Choosing the denominator

All four records contribute to attendance. Only three have a known duration. Their total is 18 minutes, so the average wait is 18 divided by 3, or 6 minutes.

A zero-minute wait means the patient was seen immediately. Removing that zero would raise the average to 9 minutes. Treating the missing duration as zero would lower it to 4.5 minutes. Neither result describes the three recorded waits.

## Groups with no measurements

If a second clinic records two visits and neither has a waiting time, its visit count is two and its count of known durations is zero. The sum and average of those durations are both NULL. There is no evidence that either patient waited zero minutes.

When a report calls for a rounded average, keeping the original measurements until the final calculation avoids accumulating rounding errors.

The smallest and largest recorded waits are 0 and 12 minutes. Their difference gives the range, which describes the spread between the two extremes. Like the average, these extremes depend only on known measurements.