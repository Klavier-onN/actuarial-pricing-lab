-- 在终端运行 .venv/bin/python -c "import duckdb; duckdb.sql(open('sql/lesson.sql').read()).show()"
-- 比较每张保单与每承保年的索赔次数。这里用保单原表的申报次数，不等于匹配的赔款笔数。
SELECT CASE WHEN Exposure < 0.25 THEN 'A. <3 months'
            WHEN Exposure < 1 THEN 'B. 3–12 months'
            ELSE 'C. >=12 months' END AS duration,
       count(*) AS policies,
       round(sum(Exposure),2) AS years,
       round(avg(ClaimNb),4) AS per_policy,
       round(sum(ClaimNb)/sum(Exposure),4) AS per_year
FROM read_parquet('data/freq.pq')
GROUP BY duration ORDER BY duration
