"""
Model building and training for Plant Disease Detection.

Supports custom CNN and transfer learning (MobileNetV2, ResNet50, EfficientNet).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import tensorflow as tf
from tensorflow.keras import Model, Sequential
from tensorflow.keras.applications import EfficientNetB0, MobileNetV2, ResNet50
from tensorflow.keras.callbacks import Callback, EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.layers import (
    BatchNormalization,
    Conv2D,
    Dense,
    Dropout,
    Flatten,
    GlobalAveragePooling2D,
    MaxPooling2D,
)
from tensorflow.keras.optimizers import Adam

from src.utils import (
    DEFAULT_EPOCHS,
    IMAGE_SIZE,
    SAVED_MODELS_DIR,
    load_training_history,
    load_training_state,
    save_class_indices,
    save_training_history,
    save_training_state,
    setup_logging,
)

logger = setup_logging(__name__)

ModelType = Literal["cnn", "mobilenetv2", "resnet50", "efficientnet"]


def build_cnn_model(
    input_shape: tuple[int, int, int] = (*IMAGE_SIZE, 3),
    num_classes: int = 38,
) -> Model:
    """
    Build a custom CNN for plant disease classification.

    Architecture: Conv2D → MaxPooling2D blocks → Flatten → Dense → Dropout → Softmax
    """
    model = Sequential(
        [
            Conv2D(32, (3, 3), activation="relu", padding="same", input_shape=input_shape),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            Dropout(0.25),
            Conv2D(64, (3, 3), activation="relu", padding="same"),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            Dropout(0.25),
            Conv2D(128, (3, 3), activation="relu", padding="same"),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            Dropout(0.25),
            Conv2D(256, (3, 3), activation="relu", padding="same"),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            Dropout(0.25),
            Flatten(),
            Dense(512, activation="relu"),
            BatchNormalization(),
            Dropout(0.5),
            Dense(256, activation="relu"),
            Dropout(0.3),
            Dense(num_classes, activation="softmax"),
        ],
        name="plant_disease_cnn",
    )
    return model


def build_transfer_model(
    backbone: ModelType,
    input_shape: tuple[int, int, int] = (*IMAGE_SIZE, 3),
    num_classes: int = 38,
    trainable_base: bool = False,
) -> Model:
    """
    Build a transfer-learning model with frozen pretrained backbone.

    Args:
        backbone: One of mobilenetv2, resnet50, efficientnet.
        trainable_base: If True, unfreeze base for fine-tuning.
    """
    inputs = tf.keras.Input(shape=input_shape)

    if backbone == "mobilenetv2":
        base = MobileNetV2(weights="imagenet", include_top=False, input_tensor=inputs)
    elif backbone == "resnet50":
        base = ResNet50(weights="imagenet", include_top=False, input_tensor=inputs)
    elif backbone == "efficientnet":
        base = EfficientNetB0(weights="imagenet", include_top=False, input_tensor=inputs)
    else:
        raise ValueError(f"Unknown backbone: {backbone}. Use mobilenetv2, resnet50, or efficientnet.")

    base.trainable = trainable_base

    x = GlobalAveragePooling2D()(base.output)
    x = Dense(256, activation="relu")(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)
    outputs = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=inputs, outputs=outputs, name=f"plant_disease_{backbone}")
    return model


def build_model(
    num_classes: int,
    model_type: ModelType = "cnn",
    input_shape: tuple[int, int, int] = (*IMAGE_SIZE, 3),
    trainable_base: bool = False,
) -> Model:
    """Factory: build and compile model by type."""
    if model_type == "cnn":
        model = build_cnn_model(input_shape=input_shape, num_classes=num_classes)
    else:
        model = build_transfer_model(
            backbone=model_type,
            input_shape=input_shape,
            num_classes=num_classes,
            trainable_base=trainable_base,
        )

    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


class EpochCheckpoint(Callback):
    """Save resume metadata after each epoch."""

    def __init__(self, total_epochs: int, model_name: str, model_type: str):
        super().__init__()
        self.total_epochs = total_epochs
        self.model_name = model_name
        self.model_type = model_type

    def on_epoch_end(self, epoch, logs=None):
        save_training_state(epoch + 1, self.total_epochs, self.model_name, self.model_type)


def get_callbacks(
    model_name: str = "plant_disease_model",
    model_type: str = "cnn",
    total_epochs: int = DEFAULT_EPOCHS,
    patience: int = 5,
) -> list:
    """Return training callbacks: EarlyStopping, ModelCheckpoint, ReduceLROnPlateau."""
    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_path = SAVED_MODELS_DIR / f"{model_name}.keras"

    return [
        EpochCheckpoint(total_epochs, model_name, model_type),
        EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1,
        ),
    ]


def _merge_history(existing: dict | None, new_history) -> dict:
    """Append new epoch metrics to prior history when resuming."""
    new_data = {k: [float(v) for v in vals] for k, vals in new_history.history.items()}
    if not existing:
        return new_data
    merged = {}
    for key in new_data:
        merged[key] = existing.get(key, []) + new_data[key]
    return merged


def train_model(
    train_generator,
    val_generator,
    model_type: ModelType = "cnn",
    epochs: int = DEFAULT_EPOCHS,
    model_name: str = "plant_disease_model",
    fine_tune: bool = False,
    resume: bool = False,
    initial_epoch: int | None = None,
) -> tuple[Model, tf.keras.callbacks.History]:
    """
    Train the classification model on provided generators.

    Args:
        train_generator: Keras DirectoryIterator for training.
        val_generator: Keras DirectoryIterator for validation.
        model_type: cnn | mobilenetv2 | resnet50 | efficientnet
        epochs: Number of training epochs.
        model_name: Filename stem for saved model.
        fine_tune: Unfreeze backbone for transfer models.

    Returns:
        Trained model and History object.
    """
    num_classes = train_generator.num_classes
    input_shape = (*train_generator.target_size, 3)
    checkpoint_path = SAVED_MODELS_DIR / f"{model_name}.keras"

    start_epoch = 0
    prior_history = None

    if resume and checkpoint_path.exists():
        logger.info("Resuming from saved model: %s", checkpoint_path)
        model = tf.keras.models.load_model(checkpoint_path)
        state = load_training_state()
        if initial_epoch is not None:
            start_epoch = initial_epoch
        elif state and state.get("model_name") == model_name:
            start_epoch = int(state.get("last_completed_epoch", 0))
        try:
            prior_history = load_training_history()
        except FileNotFoundError:
            prior_history = None
        logger.info("Continuing from epoch %d (target total epochs: %d)", start_epoch + 1, epochs)
    else:
        logger.info("Building %s model with %d classes...", model_type, num_classes)
        model = build_model(
            num_classes=num_classes,
            model_type=model_type,
            input_shape=input_shape,
            trainable_base=fine_tune,
        )
        model.summary(print_fn=logger.info)

    callbacks = get_callbacks(
        model_name=model_name, model_type=model_type, total_epochs=epochs
    )
    steps_per_epoch = max(1, train_generator.samples // train_generator.batch_size)
    validation_steps = max(1, val_generator.samples // val_generator.batch_size)

    if start_epoch >= epochs:
        logger.warning("Already completed %d epochs (target %d). Run evaluate instead.", start_epoch, epochs)
        return model, None

    # Save early so evaluate works even if training is stopped with Ctrl+C
    save_class_indices(train_generator.class_indices)

    logger.info("Training epochs %d to %d ...", start_epoch + 1, epochs)
    history = model.fit(
        train_generator,
        initial_epoch=start_epoch,
        epochs=epochs,
        validation_data=val_generator,
        steps_per_epoch=steps_per_epoch,
        validation_steps=validation_steps,
        callbacks=callbacks,
        verbose=1,
    )

    # Persist class mapping and history
    save_class_indices(train_generator.class_indices)
    merged = _merge_history(prior_history, history)
    path = SAVED_MODELS_DIR / "training_history.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2)
    save_training_state(epochs, epochs, model_name, model_type)

    final_path = SAVED_MODELS_DIR / f"{model_name}_final.keras"
    model.save(final_path)
    logger.info("Model saved to %s", final_path)

    return model, history
