"""Frame-rate sweep for a synthetic transverse wake signal."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def sweep():
    rng = np.random.default_rng(25)
    truth = rng.uniform(9, 15, 400)
    phase = rng.uniform(0, 2*np.pi, (2, 400))
    records = []
    for fps in [16, 20, 24, 28, 32, 48, 64]:
        time = np.arange(4*fps) / fps
        angle = 2*np.pi*truth[:, None]*time
        clean = np.sin(angle + phase[0, :, None]) + .25*np.sin(2*angle + phase[1, :, None])
        signal = clean + rng.normal(0, .35, clean.shape)
        tapered = (signal - signal.mean(axis=1, keepdims=True))*np.hanning(time.size)
        power = abs(np.fft.rfft(tapered, axis=1))**2
        peaks = (1 + power[:, 1:].argmax(axis=1)) / 4
        alias = abs((truth + fps/2) % fps - fps/2)
        for i, estimate in enumerate(peaks):
            records.append((i, fps, truth[i], alias[i], estimate))
    return pd.DataFrame(records, columns=['trial','fps','true_hz','folded_hz','estimate_hz'])


def report(data):
    data = data.assign(error=(data.estimate_hz-data.true_hz).abs())
    summary = data.groupby('fps').error.agg(median_hz='median', within_half_hz=lambda x: (x <= .5).mean())
    print(summary.round(4))
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout='constrained', sharey=True)
    for ax, fps in zip(axes, [20, 32]):
        d = data[data.fps == fps].sort_values('true_hz')
        ax.plot(d.true_hz, d.true_hz, '--', color='gray', label='True frequency')
        ax.scatter(d.true_hz, d.estimate_hz, s=8, alpha=.35, label='Estimated peak')
        ax.plot(d.true_hz, d.folded_hz, color='darkorange', label='Predicted alias')
        ax.set(title=f'{fps} frames per second', xlabel='True frequency (Hz)')
    axes[0].set_ylabel('Observed frequency (Hz)')
    axes[0].legend(fontsize=8)
    fig.savefig('sampling.png', dpi=140)
    data.to_csv('trials.csv', index=False)
    summary.to_csv('summary.csv')
    plt.show()


if __name__ == '__main__':
    report(sweep())
