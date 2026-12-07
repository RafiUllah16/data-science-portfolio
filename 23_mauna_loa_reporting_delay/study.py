"""Historical CO2 forecast errors under simulated reporting delays."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def design(time):
    columns = [np.ones_like(time), time]
    for harmonic in (1, 2):
        phase = 2 * np.pi * harmonic * time
        columns.extend([np.sin(phase), np.cos(phase)])
    return np.column_stack(columns)


def predict(history, target):
    dates = history.index
    time = (dates - target).days.to_numpy() / 365.2425
    coefficients = np.linalg.lstsq(design(time), history.to_numpy(), rcond=None)[0]
    baseline_date = target - pd.Timedelta(weeks=52)
    nearest = np.argmin(abs(dates - baseline_date))
    return {'Last report': history.iloc[-1], 'Seasonal repeat': history.iloc[nearest],
            'Trend and harmonics': design(np.array([0.]))[0] @ coefficients}


def run(data):
    data = data.dropna().sort_index()
    assert data.index.is_unique and (data.index.dayofweek == 5).all()
    rows = []
    for origin in pd.date_range('1990-01-06', '2001-06-30', freq='4W-SAT'):
        for delay in (0, 4, 12):
            cutoff = origin - pd.Timedelta(weeks=delay)
            history = data.loc[cutoff - pd.DateOffset(years=5):cutoff]
            assert history.index.max() <= cutoff
            for horizon in (1, 4, 13, 26):
                target = origin + pd.Timedelta(weeks=horizon)
                if target not in data.index:
                    continue
                for method, estimate in predict(history, target).items():
                    rows.append((origin, target, delay, horizon, method, estimate, data[target]))
    scores = pd.DataFrame(rows, columns=['origin','target','delay','horizon','method','forecast','observed'])
    scores['absolute_error'] = abs(scores.forecast - scores.observed)
    assert scores.groupby(['origin','target']).size().eq(9).all()
    summary = scores.groupby(['delay','horizon','method']).absolute_error.agg(['mean','median','count']).reset_index()
    scores.to_csv('forecasts.csv',index=False)
    summary.to_csv('summary.csv',index=False)
    fig, axes = plt.subplots(1,3,figsize=(11,3.8),sharey=True,layout='constrained')
    for ax,(delay,frame) in zip(axes,summary.groupby('delay')):
        for method, values in frame.groupby('method'):
            ax.plot(values.horizon,values['mean'],marker='o',label=method)
        ax.set(title=f'{delay}-week reporting delay',xlabel='Forecast horizon (weeks)',xticks=[1,4,13,26])
    axes[0].set_ylabel('Mean absolute error (ppm)')
    axes[-1].legend(fontsize=8)
    fig.savefig('reporting-delay.svg')
    print(summary.round(3).to_string(index=False))
    return fig


if __name__ == '__main__':
    raw = pd.read_csv('co2.csv',parse_dates=['date'],index_col='date')
    run(raw.co2)
