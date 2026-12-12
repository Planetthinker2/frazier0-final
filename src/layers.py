import math
import tensorflow as tf
from tensorflow import keras
from src.activations import get_activation


class ResidualConv(keras.layers.Layer):

    def __init__(self, kernel_size=3, activation="relu", dropout=0.1,
                 alpha_init=0.1, **kwargs):
        super().__init__(**kwargs)
        self.kernel_size = kernel_size
        self.activation_name = activation
        self.dropout_rate = dropout
        self.alpha_init = alpha_init

    def build(self, input_shape):
        channels = int(input_shape[-1])
        
        self.conv = keras.layers.Conv2D(
            channels, self.kernel_size, padding="same",
            kernel_initializer="he_normal", use_bias=False)
        self.act = get_activation(self.activation_name)
        self.bn = keras.layers.BatchNormalization()
        self.drop = keras.layers.Dropout(self.dropout_rate)
        
        self.log_alpha = self.add_weight(
            name="log_alpha", shape=(),
            initializer=keras.initializers.Constant(math.log(self.alpha_init)),
            trainable=True)
        
        self.conv.build(input_shape)
        self.bn.build(input_shape)
        super().build(input_shape)

    def call(self, x, training=None):
        h = self.conv(x)
        h = self.act(h)
        h = self.bn(h, training=training)
        h = self.drop(h, training=training)
        alpha = tf.cast(tf.exp(self.log_alpha), h.dtype)  
        return x + alpha * h

    def get_config(self):
        config = super().get_config()
        config.update({
            "kernel_size": self.kernel_size,
            "activation": self.activation_name,
            "dropout": self.dropout_rate,
            "alpha_init": self.alpha_init,
        })
        return config


class SqueezeExcite2D(keras.layers.Layer):
    """Squeeze-and-Excitation block: GAP -> Dense(C/r) -> Act -> Dense(C) -> sigmoid.

    The sigmoid output is a per-channel gate that rescales the input.
    """

    def __init__(self, channels, reduction=16, activation="relu", **kwargs):
        super().__init__(**kwargs)
        self.channels = channels
        self.reduction = reduction
        self.activation_name = activation
        hidden = max(channels // reduction, 1)
        self.gap = keras.layers.GlobalAveragePooling2D(keepdims=True)
        self.fc1 = keras.layers.Dense(hidden, kernel_initializer="he_normal")
        self.act = get_activation(activation)
        self.fc2 = keras.layers.Dense(channels)

    def call(self, x):
        s = self.gap(x)            
        s = self.fc1(s)
        s = self.act(s)
        s = self.fc2(s)
        gate = tf.sigmoid(s)       
        return x * gate            

    def get_config(self):
        config = super().get_config()
        config.update({
            "channels": self.channels,
            "reduction": self.reduction,
            "activation": self.activation_name,
        })
        return config