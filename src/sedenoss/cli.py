"""Command-line entry point: ``sedenoss fit|validate|test --config ...``."""

from __future__ import annotations

from lightning.pytorch.cli import LightningCLI

from sedenoss.data import SeismicDataModule
from sedenoss.module import Separator


class _CLI(LightningCLI):
    def add_arguments_to_parser(self, parser) -> None:
        # One source of truth for settings the model and the data must agree on.
        parser.link_arguments("data.n_sources", "model.n_sources")
        parser.link_arguments("data.sampling_rate", "model.sampling_rate")


def main(args: list[str] | None = None) -> None:
    _CLI(
        Separator,
        SeismicDataModule,
        seed_everything_default=42,
        save_config_kwargs={"overwrite": True},
        args=args,
    )


if __name__ == "__main__":
    main()
