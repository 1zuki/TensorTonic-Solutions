SELECT
    product_name AS name,
    category,
    CASE
        WHEN unit_price IS NULL OR units_in_stock is null then null
        else unit_price * units_in_stock
    END AS inventory_value
FROM products;