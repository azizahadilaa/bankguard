-- Q1. KPI portofolio
SELECT COUNT(*) AS n_nasabah,
       ROUND(AVG(default_flag) * 100, 2) AS default_rate_pct,
       SUM(limit_bal) AS total_limit,
       ROUND(AVG(limit_bal)) AS rata2_limit
FROM loans_clean;

-- Q2. Default rate per band limit kredit
SELECT CASE WHEN limit_bal < 50000  THEN '1. < 50 rb'
            WHEN limit_bal < 100000 THEN '2. 50-100 rb'
            WHEN limit_bal < 200000 THEN '3. 100-200 rb'
            WHEN limit_bal < 400000 THEN '4. 200-400 rb'
            ELSE '5. >= 400 rb' END AS limit_band,
       COUNT(*) AS n,
       ROUND(AVG(default_flag) * 100, 2) AS default_rate_pct
FROM loans_clean
GROUP BY 1 ORDER BY 1;

-- Q3. Default rate per kelompok usia
SELECT CASE WHEN age < 25 THEN '1. < 25'
            WHEN age < 35 THEN '2. 25-34'
            WHEN age < 45 THEN '3. 35-44'
            WHEN age < 55 THEN '4. 45-54'
            ELSE '5. >= 55' END AS age_band,
       COUNT(*) AS n,
       ROUND(AVG(default_flag) * 100, 2) AS default_rate_pct
FROM loans_clean
GROUP BY 1 ORDER BY 1;

-- Q4. Hubungan keterlambatan bulan terakhir dengan gagal bayar
SELECT pay_1, COUNT(*) AS n,
       ROUND(AVG(default_flag) * 100, 2) AS default_rate_pct
FROM loans_clean
GROUP BY pay_1 ORDER BY pay_1;

-- Q5. Kontribusi tiap segmen pendidikan terhadap total gagal bayar (window function)
SELECT education,
       COUNT(*) AS n,
       SUM(default_flag) AS n_default,
       ROUND(100.0 * SUM(default_flag) / SUM(SUM(default_flag)) OVER (), 2) AS pct_dari_total_default
FROM loans_clean
GROUP BY education ORDER BY n_default DESC;

-- Q6. Nasabah "watchlist": pernah telat >= 2 bulan dalam 6 bulan terakhir
SELECT COUNT(*) FILTER (WHERE GREATEST(pay_1, pay_2, pay_3, pay_4, pay_5, pay_6) >= 2) AS n_watchlist,
       ROUND(100.0 * COUNT(*) FILTER (WHERE GREATEST(pay_1, pay_2, pay_3, pay_4, pay_5, pay_6) >= 2) / COUNT(*), 2) AS pct_watchlist
FROM loans_clean;