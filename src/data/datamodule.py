from typing import Any, Dict, Optional, Tuple

import torch
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

import ipdb
from src.data.dataset import VideoDatasetSourceAndTarget, Dataset


class DataModule(LightningDataModule):
    """Lightning data module storing the preprocessing informatino for the dataset.

    This contanis the cropping / etc. Transforms needed on the set.
    """

    def __init__(
        self,
        batch_size: int,
        num_workers: int,
        pin_memory: bool,
        domain_shift: bool = False,
        num_frames: int = 16,
        train_metadata_path: str = None,
        source_train_metadata_path: str = None,
        target_train_metadata_path: str = None,
        val_metadata_path: str = None,
        test_metadata_path: str = None,
    ) -> None:
        """Initialize a `DataModule`.

        :param data_dir: The data directory. Defaults to `"data/"`.
        :param batch_size: The batch size. Defaults to `64`.
        :param num_workers: The number of workers. Defaults to `0`.
        :param pin_memory: Whether to pin memory. Defaults to `False`.
        """
        super().__init__()


        self.save_hyperparameters(logger=False)
        self.domain_shift = domain_shift 
        self.data_train: Optional[Dataset] = None
        self.data_val: Optional[Dataset] = None
        self.data_test: Optional[Dataset] = None
        self.num_frames = num_frames

        self.batch_size_per_device = batch_size
        # Add this to a config; 
        self.metadata_train_source = source_train_metadata_path
        self.metadata_train_target = target_train_metadata_path
        self.metadata_train = train_metadata_path
        self.metadata_val = val_metadata_path
        self.metadata_test = test_metadata_path

    @property
    def num_classes(self) -> int:
        """Get the number of classes.
        """
        return 12

    def prepare_data(self) -> None:
        """Download data if needed.

        Lightning ensures that `self.prepare_data()` is called only within a single process on CPU,
        so you can safely add your downloading logic within. In case of multi-node training, the
        execution of this hook depends upon `self.prepare_data_per_node()`.
        """
        pass

    def setup(self, stage: Optional[str] = None) -> None:
        """Load data. Set variables: `self.data_train`, `self.data_val`, `self.data_test`.

        This method is called by Lightning before `trainer.fit()`, `trainer.validate()`, `trainer.test()`, and
        `trainer.predict()`, so be careful not to execute things like random split twice! Also, it is called after
        `self.prepare_data()` and there is a barrier in between which ensures that all the processes proceed to
        `self.setup()` once the data is prepared and available for use.

        :param stage: The stage to setup. Either `"fit"`, `"validate"`, `"test"`, or `"predict"`. Defaults to ``None``.
        """
        # Divide batch size by the number of devices.
        if self.trainer is not None:
            if self.hparams.batch_size % self.trainer.world_size != 0:
                raise RuntimeError(
                    f"Batch size ({self.hparams.batch_size}) is not divisible by the number of devices ({self.trainer.world_size})."
                )
            self.batch_size_per_device = self.hparams.batch_size // self.trainer.world_size

        # load and split datasets only if not loaded already
        if self.domain_shift:
            if self.metadata_train_source is not None and self.metadata_train_target is not None:
            

                self.data_train_source = Dataset(
                    metadata=self.metadata_train_source,
                    mode='train',
                    clip_len=self.num_frames
                )

                self.data_train_target = Dataset(
                    metadata=self.metadata_train_target,
                    mode='train',
                    clip_len=self.num_frames
                )
                self.data_train = VideoDatasetSourceAndTarget(
                    self.data_train_source, self.data_train_target
                )
        else:
            if self.metadata_train_source is not None:
                self.data_train = Dataset(
                    metadata=self.metadata_train_source,
                    mode='train',
                    clip_len=self.num_frames
                )

        if self.metadata_val is not None:
            self.data_val = Dataset(
                metadata=self.metadata_val,
                mode='val',
                clip_len=self.num_frames
            )
            self.data_val.num_clips = 1

        if self.metadata_test is not None:
            self.data_test = Dataset(
                metadata=self.metadata_test,
                mode='test',
                clip_len=self.num_frames
            )




    def train_dataloader(self) -> DataLoader[Any]:
        """Create and return the train dataloader.

        :return: The train dataloader.
        """
        
        return DataLoader(
            dataset=self.data_train,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=True,
        )

    def val_dataloader(self) -> DataLoader[Any]:
        """Create and return the validation dataloader.

        :return: The validation dataloader.
        """
        print("Creating val dataloader")
        #ipdb.set_trace()
        return DataLoader(
            dataset=self.data_val,
            batch_size=1,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
        )

    def test_dataloader(self) -> DataLoader[Any]:
        """Create and return the test dataloader.

        :return: The test dataloader.
        """
        print("Creating test dataloader")
        return DataLoader(
            dataset=self.data_test,
            batch_size=1, #self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
        )

    def teardown(self, stage: Optional[str] = None) -> None:
        """Lightning hook for cleaning up after `trainer.fit()`, `trainer.validate()`,
        `trainer.test()`, and `trainer.predict()`.

        :param stage: The stage being torn down. Either `"fit"`, `"validate"`, `"test"`, or `"predict"`.
            Defaults to ``None``.
        """
        pass

    def state_dict(self) -> Dict[Any, Any]:
        """Called when saving a checkpoint. Implement to generate and save the datamodule state.

        :return: A dictionary containing the datamodule state that you want to save.
        """
        return {}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Called when loading a checkpoint. Implement to reload datamodule state given datamodule
        `state_dict()`.

        :param state_dict: The datamodule state returned by `self.state_dict()`.
        """
        pass


if __name__ == "__main__":
    _ = DataModule()
