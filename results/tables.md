### Main model comparison

| Variant | Accuracy | Macro-F1 | Top-5 | Params | Latency ms/img (bs=1) |
|---|---|---|---|---|---|
| Baseline CNN | 0.5853 | 0.5624 | 0.9798 | 483,111 | 28.2 |
| Augmented CNN | 0.6163 | 0.5463 | 0.9847 | 483,111 | 27.7 |
| CustomNet (ReLU, CE) | 0.6084 | 0.5524 | 0.9820 | 488,742 | 48.8 |
| Transfer (MobileNetV2) | n/a | n/a | n/a | n/a | n/a |

### Ablation 1: activation

| Variant | Accuracy | Macro-F1 | Top-5 | Params | Latency ms/img (bs=1) |
|---|---|---|---|---|---|
| ReLU | 0.6084 | 0.5524 | 0.9820 | 488,742 | 48.8 |
| Swish | 0.6255 | 0.5736 | 0.9879 | 488,742 | 63.1 |
| HardSwish | 0.6140 | 0.5590 | 0.9812 | 488,742 | 49.8 |

### Ablation 2: loss

| Variant | Accuracy | Macro-F1 | Top-5 | Params | Latency ms/img (bs=1) |
|---|---|---|---|---|---|
| Cross-entropy | 0.6084 | 0.5524 | 0.9820 | 488,742 | 48.8 |
| Label smoothing (eps=0.1) | 0.6108 | 0.5458 | 0.9820 | 488,742 | 45.3 |
| Focal (gamma=2) | 0.6140 | 0.5537 | 0.9850 | 488,742 | 45.1 |

### Ablation 3: layers

| Variant | Accuracy | Macro-F1 | Top-5 | Params | Latency ms/img (bs=1) |
|---|---|---|---|---|---|
| Without ResidualConv+SE | 0.6163 | 0.5463 | 0.9847 | 483,111 | 27.7 |
| With ResidualConv+SE | 0.6084 | 0.5524 | 0.9820 | 488,742 | 48.8 |

### Per-class F1 (test set)

| Run | angry | disgust | fear | happy | sad | surprise | neutral |
|---|---|---|---|---|---|---|---|
| augmented_relu_ce_s42 | 0.549 | 0.278 | 0.379 | 0.840 | 0.461 | 0.741 | 0.575 |
| baseline_relu_ce_s42 | 0.506 | 0.471 | 0.447 | 0.816 | 0.512 | 0.741 | 0.444 |
| custom_hardswish_ce_aug_s42 | 0.521 | 0.331 | 0.385 | 0.844 | 0.491 | 0.741 | 0.600 |
| custom_relu_ce_aug_s42 | 0.526 | 0.312 | 0.359 | 0.845 | 0.515 | 0.749 | 0.560 |
| custom_relu_focal_aug_s42 | 0.530 | 0.361 | 0.369 | 0.839 | 0.437 | 0.749 | 0.590 |
| custom_relu_ls_aug_s42 | 0.518 | 0.295 | 0.340 | 0.844 | 0.522 | 0.747 | 0.554 |
| custom_swish_ce_aug_s42 | 0.531 | 0.379 | 0.388 | 0.849 | 0.534 | 0.744 | 0.591 |
