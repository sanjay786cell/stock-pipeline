with features as (
    select * from {{ source('processed', 'stock_features') }}
),

predictions as (
    select * from {{ source('ml', 'predictions') }}
),

joined as (
    select
        f.ticker,
        f.date,
        round(cast(f.close as numeric), 2)        as close,
        round(cast(f.sma_7 as numeric), 2)        as sma_7,
        round(cast(f.sma_30 as numeric), 2)       as sma_30,
        round(cast(f.daily_return as numeric), 4) as daily_return_pct,
        round(cast(f.volatility_7 as numeric), 4) as volatility_7,
        round(cast(f.volume_spike as numeric), 2) as volume_spike,
        f.target                                   as actual_direction,
        p.prediction                               as predicted_direction,
        p.correct                                  as prediction_correct,
        case
            when f.close > f.sma_7  and f.sma_7  > f.sma_30 then 'BULLISH'
            when f.close < f.sma_7  and f.sma_7  < f.sma_30 then 'BEARISH'
            else 'NEUTRAL'
        end as trend_signal
    from features f
    left join predictions p
        on f.ticker = p.ticker and f.date = p.date
)

select * from joined
order by ticker, date desc
