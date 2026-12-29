SELECT name, salary
FROM employees
WHERE (department = 'Engineering' OR department = 'Marketing') AND SALARY > 70000