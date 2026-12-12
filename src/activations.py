import tensorflow as tf
from tensorflow import keras


class Swish(keras.layers.Layer):
    

    def __init__(self, learnable_beta=False, **kwargs):
        super().__init__(**kwargs)
        self.learnable_beta = learnable_beta

    def build(self, input_shape):
        if self.learnable_beta:
            self.log_beta = self.add_weight(
                name="log_beta", shape=(), initializer="zeros", trainable=True
            )
        super().build(input_shape)

    def call(self, x):
        if self.learnable_beta:
            
            beta = tf.cast(tf.exp(self.log_beta), x.dtype)
            return x * tf.sigmoid(beta * x)
        return x * tf.sigmoid(x)

    def get_config(self):
        config = super().get_config()
        config.update({"learnable_beta": self.learnable_beta})
        return config


@tf.custom_gradient
def hard_swish(x):
    """HardSwish: y = x * relu6(x + 3) / 6, with a hand-written backward pass."""
    y = x * tf.nn.relu6(x + 3.0) / 6.0

    def grad(dy):
        
        g = tf.where(
            x < -3.0,
            tf.zeros_like(x),
            tf.where(x > 3.0, tf.ones_like(x), (2.0 * x + 3.0) / 6.0),
        )
        return dy * g

    return y, grad


class HardSwish(keras.layers.Layer):
    """Keras layer wrapper around the custom-gradient hard_swish function."""

    def call(self, x):
        return hard_swish(x)


def get_activation(name):
    """Return an activation layer by name (used for the activation ablation)."""
    name = name.lower()
    if name == "relu":
        return keras.layers.ReLU()
    if name == "swish":
        return Swish()
    if name == "swish_learnable":
        return Swish(learnable_beta=True)
    if name == "hardswish":
        return HardSwish()
    raise ValueError(f"Unknown activation: {name}")
