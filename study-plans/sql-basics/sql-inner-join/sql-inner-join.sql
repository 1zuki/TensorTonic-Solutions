SELECT employees.name, employees.salary, departments.dept_name
FROM employees
JOIN departments ON departments.id = employees.dept_id
ORDER BY employees.name ASC NULLS LAST;