with source as (
    select * from {{ source('raw', 'stock_prices') }}
),

cleaned as (
    select
        ticker,
        date,
        round(cast(open as numeric), 2)   as open,
        round(cast(high as numeric), 2)   as high,
        round(cast(low as numeric), 2)    as low,
        round(cast(close as numeric), 2)  as close,
        volume,
        ingested_at
    from source
    where close is not null
      and volume > 0
)

select * from cleaned
