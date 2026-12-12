import tensorflow as tf
from tensorflow import keras


class MacroF1(keras.metrics.Metric):
    def __init__(self, num_classes=7, name="macro_f1", **kwargs):
        super().__init__(name=name, **kwargs)
        self.num_classes = num_classes
        self.cm = self.add_weight(
            name="cm", shape=(num_classes, num_classes),
            initializer="zeros", dtype="float32")

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        y_hat = tf.argmax(y_pred, axis=-1, output_type=tf.int32)
        batch_cm = tf.math.confusion_matrix(
            y_true, y_hat, num_classes=self.num_classes, dtype=tf.float32)
        self.cm.assign_add(batch_cm)

    def result(self):
        tp = tf.linalg.diag_part(self.cm)
        fp = tf.reduce_sum(self.cm, axis=0) - tp
        fn = tf.reduce_sum(self.cm, axis=1) - tp
        f1 = 2.0 * tp / (2.0 * tp + fp + fn + 1e-7)  # per-class F1
        return tf.reduce_mean(f1)

    def reset_state(self):
        self.cm.assign(tf.zeros((self.num_classes, self.num_classes)))

    def get_config(self):
        config = super().get_config()
        config.update({"num_classes": self.num_classes})
        return config


class TopKAccuracy(keras.metrics.SparseTopKCategoricalAccuracy):
    

    def __init__(self, k=1, name=None, **kwargs):
        super().__init__(k=k, name=name or f"top{k}_acc", **kwargs)