import timm

ARCH_NAME = "tf_mobilenetv3_small_minimal_100"
DEFAULT_VARIANT = "tf_mobilenetv3_small_minimal_100"
MODEL_CONFIGS = {"tf_mobilenetv3_small_minimal_100": {"input_size": 224, "params_M": 1.025}}


def build_model(name="tf_mobilenetv3_small_minimal_100", num_classes=5, in_channels=3, pretrained=True, **kwargs):
    use_pre = bool(pretrained) and timm.is_model_pretrained("tf_mobilenetv3_small_minimal_100")
    if pretrained and not use_pre:
        print(f"[{name}] No ImageNet-1K pretrained weights in timm for 'tf_mobilenetv3_small_minimal_100'; training from scratch.")
    model = timm.create_model(
        "tf_mobilenetv3_small_minimal_100",
        pretrained=use_pre,
        num_classes=num_classes,
        in_chans=in_channels,
    )
    model.num_classes = num_classes
    return model
