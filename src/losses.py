import tensorflow as tf
from tensorflow import keras


class LabelSmoothingCrossEntropy(keras.losses.Loss):
    
    def __init__(self, eps=0.1, name="label_smoothing_ce", **kwargs):
        super().__init__(name=name, **kwargs)
        if not 0.0 <= eps <= 0.2:
            raise ValueError("eps must be in [0, 0.2]")
        self.eps = eps

    def call(self, y_true, y_pred):
        y_true = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        logp = tf.nn.log_softmax(tf.cast(y_pred, tf.float32), axis=-1)
        nll = -tf.gather(logp, y_true, axis=1, batch_dims=1)  # -log p(true class)
        smooth = -tf.reduce_mean(logp, axis=-1)               # uniform-target term
        return (1.0 - self.eps) * nll + self.eps * smooth

    def get_config(self):
        config = super().get_config()
        config.update({"eps": self.eps})
        return config


class FocalLossMulticlass(keras.losses.Loss):
    
    def __init__(self, alpha=None, gamma=2.0, name="focal_loss", **kwargs):
        super().__init__(name=name, **kwargs)
        self.alpha = alpha
        self.gamma = gamma

    def call(self, y_true, y_pred):
        y_true = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        logp = tf.nn.log_softmax(tf.cast(y_pred, tf.float32), axis=-1)
        logp_t = tf.gather(logp, y_true, axis=1, batch_dims=1)  # log p_t
        pt = tf.exp(logp_t)
        loss = -tf.pow(1.0 - pt, self.gamma) * logp_t
        if self.alpha is not None:
            alpha = tf.constant(self.alpha, dtype=tf.float32)
            loss = loss * tf.gather(alpha, y_true)
        return loss

    def get_config(self):
        config = super().get_config()
        config.update({"alpha": self.alpha, "gamma": self.gamma})
        return config