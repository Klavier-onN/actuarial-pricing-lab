-- 先按保单汇总赔款，避免多次索赔重复计算承保时长
WITH paid AS (
 SELECT IDpol, count(*) AS n_paid, sum(ClaimAmount) AS loss
 FROM read_parquet('data/sev.pq') GROUP BY IDpol
)
SELECT f.*, coalesce(n_paid,0) AS paid, coalesce(loss,0) AS amount
FROM read_parquet('data/freq.pq') f LEFT JOIN paid USING(IDpol)
ORDER BY IDpol
