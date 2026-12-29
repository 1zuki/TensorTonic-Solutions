# One row per group

A bike rental log has one row per trip. A station report needs one row per starting station. Choosing the **grouping key** decides which trips contribute to the same summary.

## From trips to stations

| Station | Trip minutes | Trips |
| --- | --- | --- |
| East | 12, 12, unknown | 3 |
| West | 8 | 1 |

East contributes one summary row with three trips and 24 known minutes. Both twelve-minute trips count because they are separate events. The trip with no recorded duration still happened, so it contributes to the trip count even though it supplies no minutes to add.

## What belongs in the result?

A station name is shared by every trip in its group. An individual rider’s name may vary, so there is no single rider to display for the station. A report by station and rider would create smaller groups and answer a different question.

Grouping determines which rows belong together. It gives no guarantee about the order in which the summaries appear. A report can order the finished groups by a calculated value, such as the number of trips.