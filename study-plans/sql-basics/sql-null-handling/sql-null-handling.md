# Missing values in SQL

A weather station reports a temperature of zero on Monday and sends no reading on Tuesday. Zero tells us something about Monday. **NULL** tells us the temperature on Tuesday is unknown.

## Why comparisons can be unknown

Was Tuesday warmer than Monday? Without Tuesday's reading, neither yes nor no is justified. Ordinary comparisons with a missing value produce **unknown**. A filter keeps only rows where its condition is true, so both “warmer” and “no warmer” leave Tuesday out.

A test for missingness asks a different question. We can tell whether a reading was recorded even when we cannot say what the temperature was.

## Empty text is still a value

Suppose the station also has a notes field. A blank note can mean the operator submitted the form without a comment. A missing note means the system has no value for that field. The two may look identical on screen, but only one is NULL.

If a report displays “unavailable” for missing notes, a deliberately blank note should stay blank. Choosing a display label changes what the reader sees. It does not decide whether the row belongs in the report.