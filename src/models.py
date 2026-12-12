from tensorflow import keras
from tensorflow.keras import layers
from src.activations import get_activation
from src.layers import ResidualConv, SqueezeExcite2D

NUM_CLASSES = 7


def conv_bn_act(x, filters, act):
    """Conv(3x3) -> BatchNorm -> activation."""
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False,
                      kernel_initializer="he_normal")(x)
    x = layers.BatchNormalization()(x)
    return get_activation(act)(x)


def build_cnn(act="relu", use_res_se=False, filters=(32, 64, 128),
              dropout=0.25, name="cnn"):

    inputs = keras.Input((48, 48, 1))
    x = inputs
    for f in filters:
        x = conv_bn_act(x, f, act)
        x = conv_bn_act(x, f, act)
        if use_res_se:
            x = ResidualConv(activation=act)(x)
            x = SqueezeExcite2D(f, reduction=8, activation=act)(x)
        else:
            x = conv_bn_act(x, f, act)
        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(dropout)(x)
    x = layers.GlobalAveragePooling2D()(x)
    outputs = layers.Dense(NUM_CLASSES)(x)  # logits (losses use from_logits)
    return keras.Model(inputs, outputs, name=name)


def build_transfer(freeze=True, dropout=0.3, weights="imagenet"):
    """MobileNetV2 backbone on 224x224x3 -> GAP -> Dropout -> Dense(7)."""
    base = keras.applications.MobileNetV2(
        include_top=False, weights=weights, input_shape=(224, 224, 3))
    base.trainable = not freeze
    inputs = keras.Input((224, 224, 3))
    x = base(inputs, training=False)  # keep BatchNorm in inference mode
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(NUM_CLASSES)(x)
    return keras.Model(inputs, outputs, name="mobilenetv2_transfer")


def unfreeze_top(model, n_layers=30):
    """Fine-tuning stage: unfreeze the last n backbone layers (BN stays frozen).
    Recompile the model after calling this."""
    base = model.layers[1]  # layer 0 is the Input, layer 1 is the backbone
    base.trainable = True
    for layer in base.layers[:-n_layers]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False