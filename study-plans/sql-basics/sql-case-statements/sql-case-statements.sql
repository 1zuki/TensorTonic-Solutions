SELECT username,
    session_count,
    CASE 
        WHEN session_count >= 50 THEN 'Power'
        WHEN session_count BETWEEN 10 AND 49 THEN 'Casual'
        ELSE 'Dormant'
    END AS activity_level,
    CASE
        WHEN platform IN ('ios', 'android') THEN 'Mobile'
        WHEN platform IN ('web', 'desktop') THEN 'Desktop'
        ELSE 'Other'
    END AS platform_type
FROM user_sessions
ORDER BY 
    CASE
        WHEN session_count >= 50 THEN 1
        WHEN session_count BETWEEN 10 and 49 THEN 2
        ELSE 3
    END,
    username ASC;