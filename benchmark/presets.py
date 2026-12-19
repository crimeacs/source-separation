"""Model and task settings used in the benchmark."""

SAMPLING_RATE = 100.0

# "dprnn-paper" is the configuration this repository shipped with: one dual-path
# block, SI-SDR loss, permutation-invariant training for both tasks.
MODELS = {
    "dprnn-paper": dict(
        arch="dprnn",
        n_layers=1,
        enc_dim=128,
        feature_dim=128,
        hidden_dim=64,
        chunk_size=200,
        window=2,
        loss="si_sdr",
        permutation_invariant=True,
        lr=1e-3,
        lr_gamma=0.9,
    ),
    "dprnn-deep": dict(
        arch="dprnn",
        n_layers=6,
        enc_dim=128,
        feature_dim=128,
        hidden_dim=64,
        chunk_size=200,
        window=2,
        loss="snr",
        lr=1e-3,
        lr_gamma=0.97,
    ),
    "tf": dict(
        arch="tf",
        n_layers=4,
        feature_dim=96,
        hidden_dim=256,
        n_heads=4,
        n_fft=64,
        hop_length=16,
        loss="snr",
        lr=1e-3,
        lr_gamma=0.97,
        weight_decay=1e-2,
    ),
    # The "tf" model with its last two blocks attending jointly across one stream per source
    # (after the De-Mix bottleneck of DeFormer), without and with exact mixture consistency.
    "tf-demix": dict(
        arch="tf",
        n_layers=4,
        n_slot_layers=2,
        feature_dim=96,
        hidden_dim=256,
        n_heads=4,
        n_fft=64,
        hop_length=16,
        loss="snr",
        lr=1e-3,
        lr_gamma=0.97,
        weight_decay=1e-2,
    ),
    "tf-demix-mc": dict(
        arch="tf",
        n_layers=4,
        n_slot_layers=2,
        mixture_consistency=True,
        feature_dim=96,
        hidden_dim=256,
        n_heads=4,
        n_fft=64,
        hop_length=16,
        loss="snr",
        lr=1e-3,
        lr_gamma=0.97,
        weight_decay=1e-2,
    ),
}

# In the denoising task the order of the outputs is known ([earthquake, noise]),
# so the upgraded models train without the permutation search.
TASKS = {
    "denoise": dict(
        data=dict(mode="denoise", snr_db_min=-5.0, snr_db_max=15.0, max_delay=20.0), permutation_invariant=False
    ),
    "separate": dict(
        data=dict(mode="separate", noise_fraction=0.0, snr_db_min=-5.0, snr_db_max=5.0, max_delay=30.0),
        permutation_invariant=True,
    ),
    # The hard, realistic case: an earthquake overlapped by noise (half of the mixtures) or by a
    # second earthquake (the other half). The network is not told which, so the order is unknown.
    "mixed": dict(
        data=dict(mode="mixed", noise_fraction=0.5, snr_db_min=-5.0, snr_db_max=10.0, max_delay=30.0),
        permutation_invariant=True,
    ),
    # What the benchmarks on real aftershock records ask for: a small earthquake up to 30 dB below a
    # large one, with noise below the small one. Three outputs: both earthquakes and the noise.
    "aftershock": dict(
        data=dict(
            mode="aftershock",
            n_sources=3,
            snr_db_min=0.0,
            snr_db_max=30.0,
            noise_snr_db_min=0.0,
            noise_snr_db_max=20.0,
            max_delay=40.0,
        ),
        permutation_invariant=True,
    ),
}
# The same two tasks with every earthquake absent in 15% of the draws, so that a model also meets
# noise alone (and, for aftershocks, a single earthquake) and learns to leave an output empty.
TASKS["denoise-full"] = dict(TASKS["denoise"], data=dict(TASKS["denoise"]["data"], empty_fraction=0.15))
TASKS["aftershock-full"] = dict(TASKS["aftershock"], data=dict(TASKS["aftershock"]["data"], empty_fraction=0.15))
# One model for every case. Outputs: [earthquake, earthquake, noise], the noise always last.
#   - the second earthquake is anywhere from as strong as the first to 30 dB below it, which covers
#     two comparable earthquakes and a mainshock with an aftershock;
#   - each earthquake is absent in 30% of the draws: 49% two earthquakes, 42% one, 9% noise alone;
#   - the noise is from 5 dB above to 20 dB below the weaker earthquake;
#   - earthquakes start anywhere from 10 s before the window to 45 s into it, as in a live stream;
#   - half of the three-component mixtures lose components, most often keeping the vertical alone.
TASKS["universal"] = dict(
    data=dict(
        mode="aftershock",
        n_sources=3,
        snr_db_min=0.0,
        snr_db_max=30.0,
        noise_snr_db_min=-5.0,
        noise_snr_db_max=20.0,
        max_delay=45.0,
        max_advance=10.0,
        empty_fraction=0.3,
        component_dropout=0.5,
    ),
    permutation_invariant=True,
)


# Ablation ladder from the paper model to "dprnn-deep", one change per step:
# paper -> slower learning-rate decay -> SNR loss -> known output order (denoising only) -> six blocks.
_PAPER = MODELS["dprnn-paper"]
LADDER = {
    "ladder-1-schedule": dict(_PAPER, lr_gamma=0.97),
    "ladder-2-snr": dict(_PAPER, lr_gamma=0.97, loss="snr"),
    "ladder-3-fixed-order": {
        k: v for k, v in dict(_PAPER, lr_gamma=0.97, loss="snr").items() if k != "permutation_invariant"
    },
}

# The dual-path RNN scaled along depth and width, everything else as in "dprnn-deep".
_DEEP = MODELS["dprnn-deep"]
SCALING = {
    "dprnn-3": dict(_DEEP, n_layers=3),
    "dprnn-12": dict(_DEEP, n_layers=12),
    "dprnn-wide": dict(_DEEP, enc_dim=256, feature_dim=256, hidden_dim=128),
    # Three blocks, all three components of the station separated together.
    "dprnn-3c": dict(_DEEP, n_layers=3, n_channels=3),
    "dprnn-universal": dict(_DEEP, n_layers=3, n_channels=3, fixed_last_sources=1),
}
LADDER = {**LADDER, **SCALING}


def model_kwargs(name: str, task: str) -> dict:
    kwargs = dict({**MODELS, **LADDER}[name])
    kwargs.setdefault("permutation_invariant", TASKS[task]["permutation_invariant"])
    kwargs["sampling_rate"] = SAMPLING_RATE
    kwargs["n_sources"] = TASKS[task]["data"].get("n_sources", 2)
    return kwargs
