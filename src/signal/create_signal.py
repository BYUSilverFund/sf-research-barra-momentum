import polars as pl
import datetime as dt
import sf_quant.data as sfd


def load_data() -> pl.DataFrame:    
    start = dt.date(1996, 1, 1)
    end = dt.date(2024, 12, 31)

    columns = [
        'date',
        'barrid',
        'ticker',
        'price',
        'return',
        'specific_return',
        'specific_risk',
        'predicted_beta'
    ]

    return (
        sfd.load_assets(
            start=start,
            end=end,
            in_universe=True,
            columns=columns
        )
        .with_columns(
            pl.col('return').truediv(100),
            pl.col('specific_return').truediv(100),
            pl.col('specific_risk').truediv(100),
        )
    )

def create_alphas(df: pl.DataFrame) -> pl.DataFrame:
    return (
        df
        .sort('barrid', 'date')
        # Compute volatility scaled idiosyncratic momentum using barra specific return
        .with_columns(
            pl.col('specific_return')
            .log1p()
            .rolling_sum(230)
            .truediv(
                pl.col("specific_return").rolling_std(230)
            )
            .shift(21)
            .over('barrid')
            .alias('barra_momentum')
        )
        # Compute cross-sectional z-scores
        .with_columns(
            pl.col('barra_momentum')
            .sub(pl.col('barra_momentum').mean())
            .truediv(pl.col('barra_momentum').std())
            .over('date')
            .alias('score')
        )
        # Compute G&K alpha
        .with_columns(
            pl.lit(.05)
            .mul(pl.col('specific_risk'))
            .mul(pl.col('score'))
            .alias('alpha')
        )
        # Compute lagged alpha
        .with_columns(
            pl.col('alpha')
            .shift(1)
            .over('barrid')
            .alias('alpha_lag')
        )
        # Apply filters
        .sort('barrid', 'date')
        .filter(
            pl.col('price').shift(1).over('barrid').ge(5),
            pl.col('barra_momentum').is_not_null(),
            pl.col("predicted_beta").is_not_null(),
            pl.col("specific_risk").is_not_null(),
        )
    )

if __name__ == "__main__":
    data = load_data()
    alphas = create_alphas(data)
    alphas.write_parquet('data/signal.parquet')
