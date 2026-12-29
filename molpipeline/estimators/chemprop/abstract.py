"""Parent class of wrapper for Chemprop to make it compatible with scikit-learn."""

import abc
import logging
from collections.abc import Sequence
from typing import Any, Literal, Self

import numpy as np
import numpy.typing as npt
import torch
from chemprop.data import MoleculeDataset, build_dataloader
from chemprop.models.model import MPNN
from lightning import pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint
from sklearn.base import BaseEstimator
from sklearn.model_selection import ShuffleSplit, StratifiedShuffleSplit
from typing_extensions import override

from molpipeline.estimators.chemprop.lightning_wrapper import get_params_trainer

logger = logging.getLogger(__name__)
_MIN_TRAINING_SAMPLES = 100


def _build_subset_datasets(
    molecule_dataset: MoleculeDataset,
    y: npt.NDArray[np.int_ | np.float64],
    training_indices: npt.NDArray[np.intp],
    validation_indices: npt.NDArray[np.intp],
) -> tuple[MoleculeDataset, MoleculeDataset]:
    """Build training and validation datasets from row indices of a dataset.

    Parameters
    ----------
    molecule_dataset : MoleculeDataset
        Dataset to take the rows from.
    y : npt.NDArray[np.int_ | np.float64]
        Targets for all rows of molecule_dataset.
    training_indices : npt.NDArray[np.intp]
        Row indices of the training subset.
    validation_indices : npt.NDArray[np.intp]
        Row indices of the validation subset.

    Returns
    -------
    tuple[MoleculeDataset, MoleculeDataset]
        Training dataset and validation dataset.

    """
    training_dataset = MoleculeDataset(
        [molecule_dataset.data[index] for index in training_indices],
        featurizer=molecule_dataset.featurizer,
        n_workers=molecule_dataset.n_workers,
    )
    validation_dataset = MoleculeDataset(
        [molecule_dataset.data[index] for index in validation_indices],
        featurizer=molecule_dataset.featurizer,
        n_workers=molecule_dataset.n_workers,
    )
    for subset_dataset, subset_indices in (
        (training_dataset, training_indices),
        (validation_dataset, validation_indices),
    ):
        subset_dataset.Y = y[subset_indices]
        subset_dataset.X_d = molecule_dataset.X_d[subset_indices]
        subset_dataset.V_fs = [molecule_dataset.V_fs[index] for index in subset_indices]
        subset_dataset.E_fs = [molecule_dataset.E_fs[index] for index in subset_indices]
        subset_dataset.V_ds = [molecule_dataset.V_ds[index] for index in subset_indices]
        subset_dataset.cache = molecule_dataset.cache
    return training_dataset, validation_dataset


# pylint: enable=duplicate-code


class ABCChemprop(BaseEstimator, abc.ABC):
    """Wrap Chemprop in a sklearn compatible Estimator.

    Attributes
    ----------
    model : MPNN
        The chemprop model to wrap.
    batch_size : int
        The batch size to use for training and prediction.
    n_jobs : int
        The number of jobs to use for processing the molecular graphs in the dataloader.
    lightning_trainer : pl.Trainer
        The lightning trainer to use for training the model.
    trainer_params : dict[str, Any]
        The parameters of the lightning trainer. This is used as the trainer is not
        compatible with the `get_params` method.

    Notes
    -----
    As the ChempropNeuralFP is a transformer and the ChempropModel is a predictor,
    this class provides the common functionality for both classes.
    Although this class does not implement abstract methods, it is marked as abstract
    to prevent instantiation.
    (without predict or transform methods this class is useless.)

    """

    model: MPNN
    batch_size: int
    n_jobs: int
    lightning_trainer: pl.Trainer
    trainer_params: dict[str, Any]

    def __init__(
        self,
        model: MPNN,
        lightning_trainer: pl.Trainer | None = None,
        batch_size: int = 64,
        n_jobs: int = 1,
        *,
        reload_best_checkpoint: bool | Literal["auto"] = "auto",
        **kwargs: Any,
    ) -> None:
        """Initialize the chemprop abstract model.

        Parameters
        ----------
        model : MPNN
            The chemprop model to wrap.
        lightning_trainer : pl.Trainer, optional
            The lightning trainer to use.
        batch_size : int, optional (default=64)
            The batch size to use.
        n_jobs : int, optional (default=1)
            The number of jobs to use.
        reload_best_checkpoint : bool | Literal["auto"], optional (default="auto")
            Whether to reload the best checkpoint after training.
            If "auto", the best checkpoint is reloaded if a checkpoint callback is used.
        kwargs : Any
            Parameters set using `set_params`.
            Can be used to modify components of the model.

        """
        self.model = model
        self.batch_size = batch_size
        self.n_jobs = n_jobs
        self.reload_best_checkpoint = reload_best_checkpoint
        if not lightning_trainer:
            lightning_trainer = pl.Trainer(
                logger=False,
                enable_checkpointing=False,
                max_epochs=500,
                enable_model_summary=False,
                callbacks=[],
            )
        self.lightning_trainer = lightning_trainer
        self.trainer_params = get_params_trainer(self.lightning_trainer)
        self.set_params(**kwargs)

    def _update_trainer(self) -> None:
        """Update the trainer for the model."""
        trainer_params = dict(self.trainer_params)
        self.lightning_trainer = pl.Trainer(**trainer_params)

    def _restore_best_checkpoint(self) -> None:
        """Restore the best checkpoint as allowed by `reload_best_checkpoint`.

        Reads the callbacks of `self.lightning_trainer`. Whether a checkpoint is loaded
        is determined by `reload_best_checkpoint`: never if False, and if "auto" only
        when a ModelCheckpoint callback is present. If True, missing the checkpoint
        callback or the best checkpoint path raises an error. If "auto" and no best
        checkpoint path is available (e.g. only `save_last` is used), the model is left
        unchanged. When loading, the state dict of the best checkpoint
        (`best_model_path` of the single ModelCheckpoint callback) is loaded into
        `self.model`.

        Raises
        ------
        RuntimeError
            If a checkpoint is requested but no checkpoint callback is found.
        RuntimeError
            If no best checkpoint path is available (with True).
        RuntimeError
            If more than one checkpoint is available.

        """
        checkpoint_callbacks = [
            callback
            for callback in self.lightning_trainer.callbacks  # type: ignore[attr-defined]
            if isinstance(callback, ModelCheckpoint)
        ]
        if self.reload_best_checkpoint is False or (
            self.reload_best_checkpoint == "auto" and not checkpoint_callbacks
        ):
            return
        if not checkpoint_callbacks:
            raise RuntimeError(
                "Best checkpoint was requested, but no checkpoint callback was found.",
            )

        best_model_path_list = [
            callback.best_model_path
            for callback in checkpoint_callbacks
            if hasattr(callback, "best_model_path") and callback.best_model_path
        ]

        if not best_model_path_list:
            if self.reload_best_checkpoint == "auto":
                # No best checkpoint was saved (e.g. save_top_k=0 with save_last);
                # keep the trained model as is.
                return
            raise RuntimeError(
                "Best checkpoint was requested, but no checkpoint callback has a "
                "best model path. Ensure that a checkpoint was saved during training.",
            )
        if len(best_model_path_list) > 1:
            raise RuntimeError(
                "Multiple checkpoint callbacks with a best model path found, but "
                "only one is expected. Please ensure that only one ModelCheckpoint "
                "callback is used in the trainer.",
            )
        best_model_path = best_model_path_list[0]
        checkpoint = torch.load(  # nosec B614
            best_model_path,
            map_location=self.model.device,
            weights_only=False,
        )
        self.model.load_state_dict(checkpoint["state_dict"])

    @override
    def fit(
        self,
        X: MoleculeDataset,
        y: Sequence[int | float] | npt.NDArray[np.int_ | np.float64],
        *,
        sample_weight: Sequence[float] | npt.NDArray[np.float64] | None = None,
        validation_set: float | MoleculeDataset | None = None,
        random_state: int | None = None,
    ) -> Self:
        """Fit the model to the data.

        Parameters
        ----------
        X : MoleculeDataset
            The input data.
        y : Sequence[int | float] | npt.NDArray[np.int_ | np.float64]
            The target data.
        sample_weight : Sequence[float] | npt.NDArray[np.float64] | None, optional
            The sample weights.
        validation_set : float | MoleculeDataset | None, optional
            Validation sample count (int), fraction (float), explicit MoleculeDataset
            with targets in Y, or None to disable validation.
        random_state : int | None, optional
            Seed used when ``validation_set`` is an integer or fraction.

        Returns
        -------
        Self
            The fitted model.

        """
        if not isinstance(y, np.ndarray):
            y = np.array(y)
        if y.ndim == 1:
            y = y.reshape(-1, 1)

        training_dataset, validation_dataset = (
            self._create_training_validation_datasets(
                X,
                y,
                validation_set,
                random_state,
            )
        )
        training_sample_count = len(training_dataset)
        if (
            validation_dataset is not None
            and not isinstance(validation_set, MoleculeDataset)
            and training_sample_count < _MIN_TRAINING_SAMPLES
        ):
            logger.warning(
                "validation_set leaves only %d training samples; fewer than %d may "
                "make model fitting unreliable.",
                training_sample_count,
                _MIN_TRAINING_SAMPLES,
            )

        X.Y = y
        if sample_weight is not None:
            for data_point, s_weight in zip(X.data, sample_weight, strict=True):
                data_point.weight = s_weight

        training_data = build_dataloader(
            training_dataset,
            batch_size=self.batch_size,
            num_workers=self.n_jobs,
        )
        if validation_dataset is None:
            self.lightning_trainer.fit(self.model, training_data)
        else:
            validation_data = build_dataloader(
                validation_dataset,
                batch_size=self.batch_size,
                num_workers=self.n_jobs,
                shuffle=False,
            )
            self.lightning_trainer.fit(self.model, training_data, validation_data)
        self._restore_best_checkpoint()

        # The trainer is reinitalized to avoid storing the training data
        self._update_trainer()
        return self

    def _create_training_validation_datasets(
        self,
        molecule_dataset: MoleculeDataset,
        y: npt.NDArray[np.int_ | np.float64],
        validation_set: float | MoleculeDataset | None,
        random_state: int | None,
    ) -> tuple[MoleculeDataset, MoleculeDataset | None]:
        """Create datasets for training and optional validation.

        Parameters
        ----------
        molecule_dataset : MoleculeDataset
            Dataset passed to fit.
        y : npt.NDArray[np.int_ | np.float64]
            Training targets.
        validation_set : float | MoleculeDataset | None
            Validation sample count, fraction, labeled dataset, or None.
        random_state : int | None
            Seed for splitting when validation_set is numeric.

        Returns
        -------
        tuple[MoleculeDataset, MoleculeDataset | None]
            Training dataset and optional validation dataset.

        Raises
        ------
        ValueError
            If the explicit validation dataset has invalid targets.
        TypeError
            If validation_set is not a supported type.

        """
        if validation_set is None:
            return molecule_dataset, None

        if isinstance(validation_set, MoleculeDataset):
            if validation_set is molecule_dataset or len(validation_set) == 0:
                raise ValueError(
                    "validation_set must be a non-empty dataset distinct from X.",
                )
            validation_targets = np.asarray(validation_set.Y).reshape(
                len(validation_set),
                -1,
            )
            if (
                validation_targets.shape[1] != y.shape[1]
                or not np.isfinite(validation_targets).any()
            ):
                raise ValueError(
                    "validation_set must have compatible targets with at least one "
                    "finite value.",
                )
            validation_set.Y = validation_targets
            return molecule_dataset, validation_set

        if isinstance(validation_set, bool) or not isinstance(
            validation_set,
            (int, float),
        ):
            raise TypeError(
                "validation_set must be an integer, a fraction, a "
                "MoleculeDataset, or None.",
            )
        stratify_labels = None
        if (
            getattr(self, "_estimator_type", None) == "classifier"
            and y.shape[1] == 1
            and np.isfinite(y).all()
        ):
            stratify_labels = y[:, 0]
        if stratify_labels is None:
            splitter: ShuffleSplit | StratifiedShuffleSplit = ShuffleSplit(
                n_splits=1,
                test_size=validation_set,
                random_state=random_state,
            )
        else:
            splitter = StratifiedShuffleSplit(
                n_splits=1,
                test_size=validation_set,
                random_state=random_state,
            )
        training_indices, validation_indices = next(
            splitter.split(np.arange(len(molecule_dataset)), stratify_labels),
        )
        return _build_subset_datasets(
            molecule_dataset,
            y,
            training_indices,
            validation_indices,
        )

    def set_params(self, **params: Any) -> Self:
        """Set the parameters of the model.

        Note
        ----
        Parameters for the trainer and the checkpoint callback are filtered out and
        added as attributes of the model.
        This is done due to incompatibility with the `get_params` method.

        Parameters
        ----------
        **params: Any
            The parameters to set.

        Returns
        -------
        Self
            The model with the new parameters.

        """
        params, trainer_params = self._filter_params(params, "lightning_trainer")
        self.trainer_params.update(trainer_params)
        super().set_params(**params)
        self._update_trainer()
        return self

    def get_params(self, deep: bool = False) -> dict[str, Any]:
        """Get the parameters of the model.

        Parameters
        ----------
        deep : bool, optional (default=False)
            Whether to get the parameters of the model.

        Returns
        -------
        dict[str, Any]
            The parameters of the model.

        Notes
        -----
        The parameters of the trainer and the model checkpoint are added irrespective
        of the `deep` parameter. This is done due to their incompatibility with the
        `get_params` and `set_params` methods.

        """
        params = super().get_params(deep)
        # Since the trainer and the model checkpoint are not compatible with the
        # `get_params` and `set_params` methods they are not passed as objects but as
        # parameters. Hence, the `deep` parameter is ignored and the parameters are
        # always returned.
        for name, value in self.trainer_params.items():
            params[f"lightning_trainer__{name}"] = value
        # set to none as the trainer is created from the parameters
        # Otherwise, the sklearn clone will fail as the trainer is updated by
        # replacing the object
        params["lightning_trainer"] = None
        return params

    @staticmethod
    def _filter_params(
        params: dict[str, Any],
        prefix: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Filter the parameters for the specified prefix.

        Parameters
        ----------
        params : dict[str, Any]
            The parameters to filter.
        prefix : str
            The prefix to filter the parameters for.

        Returns
        -------
        dict[str, Any]
            The filtered parameters for the model.
        dict[str, Any]
            The filtered parameters for the trainer.

        """
        trainer_params = {}
        other_params = {}
        for key, value in params.items():
            if key.startswith(f"{prefix}__"):
                trainer_params[key.split("__")[1]] = value
            else:
                other_params[key] = value
        return other_params, trainer_params
