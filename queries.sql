
%%writefile queries.sql

-- ============================================
-- q01_filter
-- Subscribers in Delhi or Pune, charges 600-900,
-- name starts with A. Return rows 6 to 15.
-- ============================================

-- name: q01_filter

SELECT
    subscriber_id,
    name,
    city,
    monthly_charges_inr
FROM subscribers
WHERE city IN ('Delhi', 'Pune')
  AND monthly_charges_inr BETWEEN 600 AND 900
  AND name LIKE 'A%'
ORDER BY monthly_charges_inr DESC, subscriber_id ASC
LIMIT 10 OFFSET 5;


-- ============================================
-- q02_plan_summary
-- Subscriber count, average charges and churn
-- percentage for each plan.
-- ============================================

-- name: q02_plan_summary

SELECT
    p.plan_id,
    COUNT(s.subscriber_id) AS subscribers,
    AVG(s.monthly_charges_inr) AS avg_charges_inr,
    SUM(s.churned) * 100.0 / COUNT(s.subscriber_id) AS churn_rate_pct
FROM plans p
INNER JOIN subscribers s
    ON p.plan_id = s.plan_id
GROUP BY p.plan_id
ORDER BY p.plan_id;


-- ============================================
-- q03_plan_leftjoin
-- Include every plan, even plans without users.
-- ============================================

-- name: q03_plan_leftjoin

SELECT
    p.plan_id,
    p.plan_name,
    COUNT(s.subscriber_id) AS subscribers
FROM plans p
LEFT JOIN subscribers s
    ON p.plan_id = s.plan_id
GROUP BY p.plan_id, p.plan_name
ORDER BY p.plan_id;


-- ============================================
-- q04_idle_agents
-- Find agents who have handled no tickets.
-- ============================================

-- name: q04_idle_agents

SELECT
    a.agent_id,
    a.agent_name
FROM agents a
LEFT JOIN tickets t
    ON a.agent_id = t.agent_id
WHERE t.ticket_id IS NULL
ORDER BY a.agent_id;


-- ============================================
-- q05_set_operations
-- Count billing and router subscribers using
-- UNION ALL, UNION, INTERSECT and EXCEPT.
-- ============================================

-- name: q05_set_operations

WITH
billing AS (
    SELECT DISTINCT subscriber_id
    FROM tickets
    WHERE category = 'Billing'
),

router AS (
    SELECT DISTINCT subscriber_id
    FROM tickets
    WHERE category = 'Router'
),

union_all_set AS (
    SELECT subscriber_id FROM billing
    UNION ALL
    SELECT subscriber_id FROM router
),

union_set AS (
    SELECT subscriber_id FROM billing
    UNION
    SELECT subscriber_id FROM router
),

intersect_set AS (
    SELECT subscriber_id FROM billing
    INTERSECT
    SELECT subscriber_id FROM router
),

billing_only_set AS (
    SELECT subscriber_id FROM billing
    EXCEPT
    SELECT subscriber_id FROM router
)

SELECT
    (SELECT COUNT(*) FROM union_all_set) AS n_union_all,
    (SELECT COUNT(*) FROM union_set) AS n_union,
    (SELECT COUNT(*) FROM intersect_set) AS n_intersect,
    (SELECT COUNT(*) FROM billing_only_set) AS n_billing_only;


-- ============================================
-- q06_slow_billing_subscribers
-- Find the five subscribers whose average
-- closed billing-ticket resolution time is
-- above the overall average.
-- ============================================

-- name: q06_slow_billing_subscribers

WITH billing_closed AS (
    SELECT
        subscriber_id,
        resolution_hours
    FROM tickets
    WHERE category = 'Billing'
      AND resolution_hours IS NOT NULL
),

subscriber_billing AS (
    SELECT
        subscriber_id,
        COUNT(*) AS n_tickets,
        AVG(resolution_hours) AS avg_hours
    FROM billing_closed
    GROUP BY subscriber_id
)

SELECT
    subscriber_id,
    n_tickets,
    avg_hours
FROM subscriber_billing
WHERE avg_hours > (
    SELECT AVG(resolution_hours)
    FROM billing_closed
)
ORDER BY avg_hours DESC, subscriber_id ASC
LIMIT 5;


-- ============================================
-- q07_top_per_city
-- Top three subscribers by monthly charges
-- in each city using three ranking functions.
-- ============================================

-- name: q07_top_per_city

WITH ranked_subscribers AS (
    SELECT
        city,
        subscriber_id,
        monthly_charges_inr,

        ROW_NUMBER() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC, subscriber_id ASC
        ) AS row_num,

        RANK() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC
        ) AS rnk,

        DENSE_RANK() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC
        ) AS dense_rnk,

        AVG(monthly_charges_inr) OVER (
            PARTITION BY city
        ) AS city_avg_charges_inr

    FROM subscribers
)

SELECT
    city,
    subscriber_id,
    monthly_charges_inr,
    row_num,
    rnk,
    dense_rnk,
    city_avg_charges_inr
FROM ranked_subscribers
WHERE row_num <= 3
ORDER BY city ASC, row_num ASC;


-- ============================================
-- q08_usage_trend
-- October usage, September usage, percentage
-- change and three-month moving average.
-- ============================================

-- name: q08_usage_trend

WITH usage_windows AS (
    SELECT
        subscriber_id,
        month,
        data_gb,

        LAG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
        ) AS previous_data_gb,

        AVG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS moving_average

    FROM monthly_usage
)

SELECT
    subscriber_id,
    data_gb AS usage_oct_gb,
    previous_data_gb AS usage_sep_gb,

    CASE
        WHEN previous_data_gb IS NULL OR previous_data_gb = 0
        THEN NULL
        ELSE ROUND(
            (data_gb - previous_data_gb) * 100.0
            / previous_data_gb,
            2
        )
    END AS usage_change_pct,

    ROUND(moving_average, 2) AS usage_3m_avg_gb

FROM usage_windows
WHERE month = '2026-10'
ORDER BY subscriber_id;


-- ============================================
-- q09_features
-- Final feature table for churn modelling.
-- ============================================

-- name: q09_features

WITH usage_windows AS (
    SELECT
        subscriber_id,
        month,
        data_gb,

        LAG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
        ) AS previous_data_gb,

        AVG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS moving_average

    FROM monthly_usage
),

usage_october AS (
    SELECT
        subscriber_id,

        CASE
            WHEN previous_data_gb IS NULL OR previous_data_gb = 0
            THEN NULL
            ELSE ROUND(
                (data_gb - previous_data_gb) * 100.0
                / previous_data_gb,
                2
            )
        END AS usage_change_pct,

        ROUND(moving_average, 2) AS usage_3m_avg_gb

    FROM usage_windows
    WHERE month = '2026-10'
),

ticket_summary AS (
    SELECT
        subscriber_id,
        COUNT(*) AS tickets_90d,
        ROUND(AVG(resolution_hours), 2) AS avg_resolution_hours
    FROM tickets
    GROUP BY subscriber_id
),

high_priority_summary AS (
    SELECT
        subscriber_id,
        COUNT(*) AS high_priority_tickets
    FROM tickets
    WHERE priority = 'High'
    GROUP BY subscriber_id
)

SELECT
    s.subscriber_id,
    p.line,
    s.contract,
    s.tenure_months,
    s.monthly_charges_inr,
    s.support_calls_30d,
    s.autopay,

    ts.tickets_90d,
    ts.avg_resolution_hours,

    hp.high_priority_tickets,

    u.usage_change_pct,
    u.usage_3m_avg_gb,

    s.cancellation_reason,
    s.retention_offer_declined,
    s.churned

FROM subscribers s

INNER JOIN plans p
    ON s.plan_id = p.plan_id

LEFT JOIN ticket_summary ts
    ON s.subscriber_id = ts.subscriber_id

LEFT JOIN high_priority_summary hp
    ON s.subscriber_id = hp.subscriber_id

LEFT JOIN usage_october u
    ON s.subscriber_id = u.subscriber_id

ORDER BY s.subscriber_id;
