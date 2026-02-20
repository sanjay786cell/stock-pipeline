with predictions as (
    select * from {{ source('ml', 'predictions') }}
)

select
    ticker,
    count(*)                                          as total_predictions,
    sum(correct)                                      as correct_predictions,
    round(cast(avg(correct) * 100 as numeric), 2)    as accuracy_pct,
    sum(case when prediction = 1 then 1 else 0 end)  as predicted_up,
    sum(case when prediction = 0 then 1 else 0 end)  as predicted_down,
    sum(case when target = 1 then 1 else 0 end)      as actual_up,
    sum(case when target = 0 then 1 else 0 end)      as actual_down
from predictions
group by ticker
order by accuracy_pct desc
