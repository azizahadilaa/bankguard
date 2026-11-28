CREATE OR REPLACE VIEW loans_clean AS
SELECT
    client_id, limit_bal, sex,
    CASE WHEN education IN (0, 5, 6) THEN 4 ELSE education END AS education,
    CASE WHEN marriage = 0 THEN 3 ELSE marriage END AS marriage,
    age,
    pay_1, pay_2, pay_3, pay_4, pay_5, pay_6,
    bill_amt1, bill_amt2, bill_amt3, bill_amt4, bill_amt5, bill_amt6,
    pay_amt1, pay_amt2, pay_amt3, pay_amt4, pay_amt5, pay_amt6,
    default_flag
FROM loans_raw;