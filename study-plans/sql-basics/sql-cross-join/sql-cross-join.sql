SELECT
    segments.segment_name,
    metrics.metric_name
FROM segments
CROSS JOIN metrics
ORDER BY
    segments.segment_name ASC NULLS LAST,
    metrics.metric_name ASC NULLS LAST;