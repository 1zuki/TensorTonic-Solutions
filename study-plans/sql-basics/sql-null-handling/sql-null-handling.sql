SELECT
    name,
    CASE
        WHEN email IS NOT NULL then email
        ELSE 'N/A'
    END AS display_email,
    CASE
        WHEN deactivated_at IS NULL THEN 'active'
        ELSE 'inactive'
    END AS status
FROM customers
WHERE phone IS NOT NULL
ORDER BY name ASC;