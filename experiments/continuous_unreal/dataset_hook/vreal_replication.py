"""Dataloader hook discovered through ProtoPNet's dataset package path.

The trainer looks modules up by name. This file is appended to that package's
search path at runtime. ``BUILDER`` is set by ``train_replication`` before
training starts. The frozen CIFAR-10 and STL-10 entry points are untouched.
"""

from __future__ import annotations


BUILDER = None


def train_dataloaders(
    data_path=None,
    train_dir="train",
    val_dir="val",
    image_size=(56, 56),
    batch_sizes=None,
    **kwargs,
):
    del train_dir, kwargs
    if BUILDER is None:
        raise RuntimeError("the replication dataloader hook was not configured")
    return BUILDER(
        data_path=data_path,
        val_dir=val_dir,
        image_size=image_size,
        batch_sizes=batch_sizes,
    )
