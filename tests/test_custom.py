import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import f1_score

from src.activations import Swish, HardSwish, hard_swish
from src.layers import ResidualConv, SqueezeExcite2D
from src.losses import LabelSmoothingCrossEntropy, FocalLossMulticlass
from src.metrics import MacroF1, TopKAccuracy


def _all_finite(grads):
    
    return all(g is not None and np.all(np.isfinite(g.numpy())) for g in grads)



def test_swish_values_and_shape():
    x = tf.constant([[-2.0, 0.0, 3.0]])
    y = Swish()(x)
    assert y.shape == x.shape
    assert abs(float(y[0, 1])) < 1e-7  # swish(0) == 0


def test_swish_learnable_beta_has_finite_grads():
    layer = Swish(learnable_beta=True)
    x = tf.random.normal((4, 10))
    with tf.GradientTape() as tape:
        loss = tf.reduce_sum(layer(x))
    grads = tape.gradient(loss, layer.trainable_variables)
    assert len(layer.trainable_variables) == 1
    assert _all_finite(grads)


def test_hardswish_known_values():
    y = HardSwish()(tf.constant([-4.0, 0.0, 4.0]))
    np.testing.assert_allclose(y.numpy(), [0.0, 0.0, 4.0], atol=1e-6)


def test_hardswish_custom_gradient_matches_autodiff():
    x = tf.constant([-5.0, -2.5, -1.0, 0.0, 1.0, 2.5, 5.0])
    with tf.GradientTape() as t1:
        t1.watch(x)
        y1 = hard_swish(x)
    g_custom = t1.gradient(y1, x)
    with tf.GradientTape() as t2:
        t2.watch(x)
        y2 = x * tf.nn.relu6(x + 3.0) / 6.0  # plain op, autodiff
    g_auto = t2.gradient(y2, x)
    np.testing.assert_allclose(g_custom.numpy(), g_auto.numpy(), atol=1e-6)



def test_residual_conv_shape_and_grads():
    layer = ResidualConv(activation="swish")
    x = tf.random.normal((2, 8, 8, 16))
    with tf.GradientTape() as tape:
        out = layer(x, training=True)
        loss = tf.reduce_sum(out)
    assert out.shape == x.shape
    assert _all_finite(tape.gradient(loss, layer.trainable_variables))


def test_squeeze_excite_shape_and_grads():
    layer = SqueezeExcite2D(channels=32, reduction=16)
    x = tf.random.normal((2, 6, 6, 32))
    with tf.GradientTape() as tape:
        out = layer(x)
        loss = tf.reduce_sum(out)
    assert out.shape == x.shape
    assert _all_finite(tape.gradient(loss, layer.trainable_variables))



def test_label_smoothing_eps0_equals_cross_entropy():
    logits = tf.random.normal((16, 7))
    y = tf.constant(np.random.randint(0, 7, 16))
    ours = LabelSmoothingCrossEntropy(eps=0.0).call(y, logits)
    ref = keras.losses.sparse_categorical_crossentropy(y, logits, from_logits=True)
    np.testing.assert_allclose(ours.numpy(), ref.numpy(), atol=1e-5)


def test_losses_stable_with_extreme_logits():
    logits = tf.constant([[1000.0, -1000.0, 0, 0, 0, 0, 0]] * 4)
    y = tf.constant([0, 1, 2, 3])
    assert np.all(np.isfinite(LabelSmoothingCrossEntropy(0.1).call(y, logits).numpy()))
    assert np.all(np.isfinite(FocalLossMulticlass(gamma=2.0).call(y, logits).numpy()))


def test_focal_gamma0_equals_cross_entropy():
    logits = tf.random.normal((16, 7))
    y = tf.constant(np.random.randint(0, 7, 16))
    focal = FocalLossMulticlass(gamma=0.0).call(y, logits)
    ref = keras.losses.sparse_categorical_crossentropy(y, logits, from_logits=True)
    np.testing.assert_allclose(focal.numpy(), ref.numpy(), atol=1e-5)



def test_macro_f1_matches_sklearn_when_streamed():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 7, 500)
    logits = rng.normal(size=(500, 7)).astype("float32")
    m = MacroF1(num_classes=7)
    m.update_state(y_true[:250], logits[:250])   # two batches -> streaming
    m.update_state(y_true[250:], logits[250:])
    expected = f1_score(y_true, logits.argmax(1), average="macro",
                        labels=list(range(7)), zero_division=0)
    assert abs(float(m.result()) - expected) < 1e-4


def test_top1_accuracy_matches_numpy():
    rng = np.random.default_rng(1)
    y_true = rng.integers(0, 7, 200)
    logits = rng.normal(size=(200, 7)).astype("float32")
    m = TopKAccuracy(k=1)
    m.update_state(y_true, logits)
    assert abs(float(m.result()) - np.mean(logits.argmax(1) == y_true)) < 1e-6



def test_tiny_model_trains_one_step():
    model = keras.Sequential([
        keras.Input((48, 48, 1)),
        keras.layers.Conv2D(8, 3, padding="same"),
        ResidualConv(),
        SqueezeExcite2D(8, reduction=2),
        keras.layers.GlobalAveragePooling2D(),
        keras.layers.Dense(7),
    ])
    model.compile(optimizer="adam", loss=LabelSmoothingCrossEntropy(0.1),
                  metrics=[MacroF1(7), TopKAccuracy(1)])
    x = np.random.rand(16, 48, 48, 1).astype("float32")
    y = np.random.randint(0, 7, 16)
    hist = model.fit(x, y, epochs=1, batch_size=8, verbose=0)
    assert np.isfinite(hist.history["loss"][0])