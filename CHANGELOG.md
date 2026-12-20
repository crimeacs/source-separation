# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Three-component models: `DPRNNTasNet(n_channels=3)` separates Z, N and E together with one scale per
  record, and a three-component model also accepts a single component.
- Absent sources: a target with no energy is scored by how quiet the estimate is (`silence`), so a model
  can be trained to return nothing for a source that is not there. `MixtureDataset(empty_fraction=...)`
  leaves earthquake sources out at random.
- `PITLoss(fixed_last=...)` keeps the last sources (noise) out of the permutation search.
- `MixtureDataset(max_advance=..., component_dropout=...)` for onsets cut by the window start and for
  stations with missing components.
- Tasks `denoise-full`, `aftershock-full` and `universal`, and models `dprnn-3c` and `dprnn-universal`.
- `evaluate_components` compares one- and three-component models; `cdiffsd_table` rebuilds the CDiffSD
  denoising protocol; `fetch_seisbench` downloads a SeisBench dataset to the volume; `train --seed`.

### Results

- Three components together are no better than one at a time (13.62 against 13.76 dB on synthetic
  mixtures; 77.5% against 77.4% of Ridgecrest analyst picks).
- On the rebuilt CDiffSD protocol the denoisers do not beat the published numbers. See the README.
- Three one-hour runs of the released model with different seeds end within 0.17 dB of each other.
- A denoiser trained with absent earthquakes stays silent on noise (99.6%) but suppresses weak
  earthquakes too, and scores below the noisy input on the CDiffSD protocol.
- A single model for every case (`universal`) recovers 69.0% of Ridgecrest analyst picks, against
  77.4% for the released model.

## [1.0.0] - 2026-12-19

The package was rewritten. The old code lived in `sedenoss/sedenoss/`; the new
code lives in `src/sedenoss/`. File names below under "Fixed" refer to the old
files.

### Fixed

Loss (`loss.py`)

- The estimates returned by the permutation-invariant loss were put in the
  wrong order for three or more sources. `reorder_source` applied the best
  permutation where its inverse was needed. With two sources the two are the
  same, so only the reordered output for three or more sources was affected;
  the loss value itself was correct.
- The loss moved its length tensor to a device chosen once at import time
  (`cuda:0` if a GPU was present, otherwise the CPU). When the model ran on any
  other device, for example on the CPU of a machine that has a GPU, or on a
  second GPU, the loss failed with a device mismatch error.

Model (`models.py`, `utils.py`)

- `overlap_and_add` in `utils.py` used the same import-time device for its
  index tensor, so the decoder failed with a device mismatch error in the same
  situations as the loss.
- The source masks were computed as a softmax of `score / score.flatten().std()`,
  where the standard deviation was taken over the whole batch. The output for
  one trace therefore depended on which other traces were in the batch, and
  changed with the batch size.
- The training, validation and test steps scaled the mixture by
  `mix / abs(mix.max())`, where the maximum was taken over the whole batch and
  was the largest signed value, not the largest absolute value. The scale of
  each input depended on the other traces in the batch, and a batch whose
  largest positive value was small was scaled wrongly. This scaling was also
  outside `forward`, so calling the model directly skipped it. Each trace is
  now scaled by its own peak inside the model, and the scale is restored at the
  output.
- `pad_input` was defined but never called. The output had the same length as
  the input only when the trace length was a multiple of the encoder stride
  (always true for the default window of 2). For other window and length
  combinations the output was shorter than the input and the loss raised an
  assertion error.
- Every training and validation step called `self.logger.experiment.flush()`
  and `add_image`. Training failed when no logger was attached, or when the
  logger was not TensorBoard.
- The model used the `on_epoch_end` hook, which no longer exists in Lightning 2,
  so the end-of-epoch figure would not be logged there.

Data (`data.py`)

- The train and validation split used `train_test_split` without a seed, so it
  was different on every run. Traces used for training in one run could be in
  the validation set of the next, for example when continuing from a checkpoint
  or evaluating a saved model. The split is now fixed by `split_seed`.
- Validation mixtures were random. In denoising mode the noise trace, and in
  separation mode both traces, were drawn at random on every access, and
  `np.random.seed()` was called inside `__getitem__`, which reseeds from the
  operating system and overrides any seed set by the user. The validation loss
  was computed on different mixtures every epoch and could not be compared
  between epochs or runs. Validation and test mixtures are now built the same
  way every time.
- There was no test split and no `test_dataloader`, so the `test_step` defined
  in the model could not be run from the data module.
- The trace length was fixed at 1800 samples through `.view(1800, 1)`, and the
  sampling rate at 30 Hz. Data of any other length raised a shape error.

Plotting and helpers (`utils.py`)

- The "Residual" panel of the logged figure showed the difference of the
  squared mixture and the squared sum of estimates, not the difference between
  the mixture and the sum of estimates.
- `plot_spectrogram` called `_spectrogram`, `uniform_filter`,
  `default_celerities` and `plot_celerities`, and `process_snr` called `ast`,
  none of which were imported or defined. Both functions raised `NameError`
  when called. `taper` referred to `self` outside a class when `max_length`
  was given. These functions are removed.

Entry point and packaging (`train.py`, `setup.py`, `requirements.txt`)

- `train.py` imported `LightningCLI` from `pytorch_lightning.utilities.cli`,
  a module that has been removed from Lightning. The training script did not
  start with a current Lightning version.
- `setup.py` declared no dependencies, so `pip install` of the package
  installed none of the libraries it needs.
- `requirements.txt` did not list `netCDF4`, although the data module opened
  files with `engine='netcdf4'`.
- `requirements.txt` pinned `torch==1.9.0`, `numpy==1.19.5` and
  `tensorflow==2.6.0`, which cannot be installed on Python 3.10 or later.

### Changed

- Source layout: the package is now in `src/sedenoss/` and is built from
  `pyproject.toml` with hatchling. Python 3.10 or later, PyTorch 2.2 or later
  and Lightning 2.2 or later are required.
- The network is now a plain `torch.nn.Module` (`DPRNNTasNet` in `models.py`).
  Training code is in a separate Lightning 2 module (`Separator` in
  `module.py`). The old `FaSNet_base` class combined both.
- Training is started with the `sedenoss` command (`sedenoss fit --config ...`)
  in place of running `train.py`. The random seed defaults to 42.
- The data module is now `SeismicDataModule`. It reads `.nc` and `.npy` files,
  loads data in `setup` and not in the constructor, drops traces that are all
  zero or contain non-finite values, and makes train, validation and test
  splits.
- Mixtures are built with a stated level: every source is scaled to unit RMS
  and then mixed at a signal-to-noise ratio drawn from a configurable range.
  The old code mixed traces at whatever amplitude they had after augmentation.
- Augmentation (random high-pass and low-pass filters, polarity flips) is done
  with SciPy. `torch-audiomentations` is no longer used.
- Tapering uses a NumPy cosine taper and is applied to traces of any length.
- The loss is `PITLoss`. It takes `(estimate, target)`, returns the loss, the
  reordered estimates and the score for each item, does not change its inputs,
  and always computes in float32. The permutation search can be turned off for
  denoising, where the source order is known.
- The stabilising constant in the loss is `1e-8` (was `1e-32`).
- The optimizer is AdamW with exponential learning-rate decay (was Ranger from
  `torchtools` with step decay). Mish comes from `torch.nn`.
- Chunking and overlap-add in the model use `unfold` and `fold`. The input is
  padded by half a window on each side so that edge samples are covered by two
  encoder frames like all others.
- The dual-path RNN can be made deeper through `n_layers`, with optional
  dropout on the RNN outputs. The benchmark presets include deeper configurations.
- Validation and test log SI-SDR and the SI-SDR improvement over the mixture,
  next to the loss. Metric names are now `train/loss`, `val/loss`,
  `val/si_sdr` and so on.
- Figures are made with matplotlib only and logged with `add_figure`.
  TensorFlow is no longer needed.
- `import sedenoss` no longer imports Lightning, TensorFlow or the training
  script. The training classes are loaded on first use.
- `SEDENOSS.ipynb` was rewritten for the new package.

### Added

- `PITLoss(metric="snr")`: a plain signal-to-noise ratio loss, which penalises
  amplitude errors, next to the scale-invariant SI-SDR loss. Functions
  `si_sdr`, `snr`, `pairwise_si_sdr`, `pairwise_snr` and `pit`.
- `tfnet.py`: `TFSeparator`, a time-frequency dual-path transformer that
  predicts the complex spectrogram of each source. Options for joint attention
  across per-source streams (`n_slot_layers`) and for forcing the estimates to
  sum to the input (`mixture_consistency`). Selected with `arch: tf`.
- Data mode `mixed`: source 0 is an earthquake, and each other source is either
  noise or another earthquake.
- Data mode `aftershock`: three sources, a strong earthquake, a weaker
  earthquake and noise, with the noise level set relative to the weaker
  earthquake.
- `max_delay`: random delay of earthquake traces, so that overlapping events
  do not always start at the same sample.
- `Separator.separate` for inference on a single trace or a batch.
- Example configurations `configs/denoise.yaml` and `configs/separate.yaml`.
- Tests under `tests/` for the loss, both models, the data pipeline, training
  and the benchmark helpers.
- Continuous integration (`.github/workflows/ci.yml`): ruff lint, ruff format
  check and pytest on Python 3.10 and 3.12.
- `benchmark/modal_app.py`: data preparation, training and evaluation on Modal,
  with model and task settings in `benchmark/presets.py`.
- Benchmarks of phase picking on overlapping earthquakes
  (`benchmark/overlap.py`), of multi-station association of picks
  (`benchmark/associate.py`), and of events injected into real records
  (the `injection` function in `benchmark/modal_app.py`).
- A measurement of aftershock decay with a measured detection function:
  the `early` function in `benchmark/modal_app.py` processes both Ridgecrest
  mainshocks in two frequency bands with added known earthquakes, and
  `benchmark/omori.py` fits the Omori-Utsu law with and without the correction.
  The same run on the 2010 El Mayor-Cucapah earthquake is in `results/omori_em.json`.
- `configs/aftershock.yaml`, the numbers behind the README tables in
  `results/`, and `benchmark/figures.py`, which draws the README figures.
- Run monitoring: `benchmark/telemetry.py` writes metrics, hardware samples and
  figures as JSON lines, and `benchmark/trackio_mirror.py` with
  `benchmark/dashboard.sh` shows them in a local Trackio dashboard.
- `CITATION.cff` and `.gitignore`.

### Removed

- `sedenoss/setup.py` and `sedenoss/requirements.txt`, replaced by
  `pyproject.toml`.
- IDE files under `sedenoss/.idea/` and the `.DS_Store` files.
- Package dependencies on TensorFlow, `torchtools`, `torch-audiomentations`,
  scikit-learn, ObsPy and pandas.
- `plot_spectrogram`, `process_snr`, `add_colorbar_axes`, `remove_pad`,
  `generate_data_samples` and `plot_tb_figure` from `utils.py`. The module now
  holds `plot_separation` only.
- The unused weight-standardised `Conv1d` and `Conv2d` classes in `models.py`,
  one of which printed the weight shape on every forward pass.
- The global `warnings.filterwarnings("ignore")` in `train.py`.
