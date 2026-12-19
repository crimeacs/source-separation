# SEDENOSS

**Separating and denoising seismic signals with a dual-path recurrent neural network.**

[![DOI](https://zenodo.org/badge/288950002.svg)](https://zenodo.org/badge/latestdoi/288950002)
[![Paper](https://img.shields.io/badge/paper-ESSOAr%2010.1002%2Fessoar.10504944.2-blue)](https://doi.org/10.1002/essoar.10504944.2)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

SEDENOSS takes one channel of one seismic station and splits it into the signals that were added
together in it: an earthquake and noise, two overlapping earthquakes, or a small earthquake hidden under
a large one. It works on the waveform directly and needs no other stations.

This repository holds the model of the 2021 paper by Artemii Novoselov, Peter Balazs and Götz Bokelmann,
rewritten in 2026 for current PyTorch, with a benchmark on real aftershock records.

![One seismogram in, the earthquakes hidden in it out: an example record, and three measurements on real aftershock records](docs/figures/visual_abstract.png)

In the first hour after the 2019 M6.4 Ridgecrest earthquake, an automatic picker working on the records
as they are finds 60 of the 176 catalogued earthquakes. The same picker working on records separated by
SEDENOSS finds 112. Picks made by analysts give 92 under the same rule.

## Install

```bash
git clone https://github.com/crimeacs/source-separation.git
cd source-separation
pip install -e .
```

Python 3.10 or newer and PyTorch 2.2 or newer.

## Use

```python
import torch
from sedenoss import Separator

model = Separator.load_from_checkpoint("sedenoss-dprnn3-aftershock.ckpt", map_location="cpu")
record = torch.randn(6000)            # 60 s of one channel at 100 Hz
sources = model.separate(record)      # [n_sources, 6000]
```

The weights of the headline model are attached to the
[v1.0.0 release](https://github.com/crimeacs/source-separation/releases/tag/v1.0.0): three outputs, in no
fixed order (two earthquakes and the noise), trained on vertical channels at 100 Hz. `SEDENOSS.ipynb` is a short
quickstart on the sample data in `sample_data/`.

To train:

```bash
sedenoss fit --config configs/aftershock.yaml    # small earthquake under a large one, plus noise
sedenoss fit --config configs/denoise.yaml       # earthquake and noise
sedenoss fit --config configs/separate.yaml      # two signals, order unknown
```

The configs point at the small sample files. For real training, point `data.data_path` and
`data.noise_path` at your own waveforms; the benchmark below uses a subset of
[STEAD](https://github.com/smousavi05/STEAD).

## Results

All models were trained on the same 100 Hz STEAD subset
([Zenodo 10.5281/zenodo.10972601](https://doi.org/10.5281/zenodo.10972601)) and scored on 5,994 held-out
mixtures. Scores are the gain in scale-invariant signal-to-distortion ratio in dB; higher is better.
"Transformer" is a time-frequency dual-path transformer in `src/sedenoss/tfnet.py`, built as a comparison.

### Synthetic mixtures

| Task | 2021 paper model | DPRNN, this release | Transformer |
|---|---|---|---|
| Denoise (earthquake + noise) | 0.70 | **8.13** | 7.99 |
| Separate (two signals) | 4.28 | 8.12 | **8.50** |
| Mixed (either of the above) | 4.34 | 8.15 | **8.90** |
| Aftershock (small event under a large one, plus noise) | n/a | 13.89 | **14.70** |

For reference, on the denoising task the pretrained DeepDenoiser from SeisBench gains 0.77 dB and a
1–20 Hz band-pass filter 0.48 dB. DeepDenoiser was trained on other data, so this is not a like-for-like
comparison.

Most of the gain over the 2021 model comes from one change. Its loss ignored amplitude and sign, so its
outputs had undefined polarity (correlation with the truth near zero). Training on plain signal-to-noise
ratio instead lifts a one-block DPRNN from 4.3 to 8.5 dB on separation. Depth adds less: three blocks
are better than one, six or twelve on the aftershock task.

### Real records: Ridgecrest 2019

The synthetic ranking does not carry over to real data, so the headline model was chosen on real data.
Fourteen broadband stations, the first hour after the M6.4, PhaseNet as the picker in every case.

| Input to the picker | Analyst picks recovered (of 2,803) | Catalogued events found (of 176) |
|---|---|---|
| Recording as it is | 55.0% | 60 |
| Transformer, then picker | 72.7% | 100 |
| **DPRNN, three blocks, then picker** | **77.4%** | **112** |
| Analyst picks | n/a | 92 |

Events are counted when at least 14 picks, including 5 P and 5 S, agree on one origin. Under that rule
the same picks with station times scrambled build 0 to 0.3 events, so chance plays no part. Earthquakes
below magnitude 2 gain most: 26% of their picks are recovered from the recording and 51% after
separation.

Separation has a cost. The picker returns about 3,900 picks on separated records against 2,100 on the
recording, and on synthetic overlaps its precision falls from 0.95 to 0.78. Use an associator, as above,
and do not treat single picks as detections.

### How much smaller can we see?

13,000 known earthquakes were added to the real records at known sizes and times. Half of them are found
when they stand 20.6 dB above the local background in the recording and 17.0 dB after separation, a
gain of about a quarter of a magnitude unit. Separation does not remove the blind time after a large
earthquake; it shortens it.

### Is the delay before aftershock decay real?

Aftershock rates follow K (t + c)^-p. Whether the delay c is physical or only reflects earthquakes missed
in the first minutes is an old question. The added earthquakes give a measured detection probability, so
the missed ones can be corrected for instead of assumed. `benchmark/omori.py` fits the delay twice: on
all picks (the naive fit), and on the periods when an event of the cutoff size could be seen, with every
pick weighted by its measured chance of detection. The rules for reading the result were written into
that file before the fits were run.

![Delay before aftershock decay, naive and corrected](docs/figures/aftershock_delay.png)

- After the M6.4 the naive delay is 4 to 26 minutes and shrinks as the size cutoff rises. Corrected, it is
  consistent with zero, with an upper limit of 25 to 160 s. The corrected rate times the time since the
  mainshock is flat from 5 minutes to 12 hours, which is what a decay with no delay looks like.
- After the M7.1 the naive delay is 26 minutes to almost 3 hours. Corrected, the fit gives about 200 s
  and excludes zero.
- The routine catalogue gives the same inflated values as the naive fit.

The M6.4 result is the solid one. The M7.1 number is not a finding yet. Its corrected rate times time
keeps rising through all 12 hours, so the sequence does not follow the simple law the fit assumes, and
a delay read off such a fit depends on the model. Usable data there also begins 17 to 40 minutes after
the mainshock, and events are picks at single stations, not located earthquakes. Simulated sequences
through the same observing periods return zero when there is no delay and recover delays of 30 s and
200 s, so the fitting method is not what creates the number.

A second large earthquake, the 2010 M7.2 El Mayor-Cucapah (14 stations, 60 to 150 km away), did not
settle it. The corrected delay there still falls from hours to minutes as the size cutoff rises, the two
detectors disagree, and the rate rises for the first 5 hours. By the rules fixed beforehand this is
unresolved. The stations sit outside the aftershock zone, and single-station counts are probably the
wrong tool at that distance; located events with magnitudes are the next step.

## Reproduce

The benchmark runs on [Modal](https://modal.com) and logs to [Trackio](https://github.com/gradio-app/trackio).

```bash
modal run --detach benchmark/modal_app.py::prepare                               # data
modal run --detach benchmark/modal_app.py::train --name dprnn-3 --task aftershock
modal run benchmark/modal_app.py::evaluate --task aftershock                     # synthetic test set
modal run benchmark/modal_app.py::ridgecrest --task aftershock                   # picks on real records
modal run benchmark/modal_app.py::associate --task aftershock                    # picks to events
modal run benchmark/modal_app.py::injection --task aftershock                    # added earthquakes
modal run --detach benchmark/modal_app.py::early                                 # both mainshocks, two bands
python benchmark/omori.py <downloaded early/ folder>                             # delay fits
python benchmark/figures.py                                                      # figures above
```

Model and task settings are in `benchmark/presets.py`. The numbers behind every table are in `results/`.

## What changed since 2021

The package was rewritten; `CHANGELOG.md` lists the bugs that were fixed, among them a wrong source order
for three or more sources and a loss that failed off the default GPU. The code as published with the
paper is kept under the tag `v0.1-paper`.

## Limits

- One channel at a time. The three components of a station are separated independently and then aligned.
- Trained on 60 s windows at 100 Hz of local earthquakes. Other distances and rates are untested.
- The real-data results come from one sequence in one region.
- No comparison yet with CDiffSD (Trappolini et al., 2024) on its own protocol.

## Cite

```bibtex
@article{novoselov2021sedenoss,
  title   = {SEDENOSS: SEparating and DENOising Seismic Signals with dual-path recurrent neural network architecture},
  author  = {Novoselov, Artemii and Balazs, Peter and Bokelmann, G{\"o}tz},
  journal = {Earth and Space Science Open Archive},
  year    = {2021},
  doi     = {10.1002/essoar.10504944.2}
}
```

The DeFormer paper (arXiv 2612.27220) informed the transformer comparison; no code from it is used.
Waveforms are from the Southern California Earthquake Data Center and STEAD.

## License

MIT.
