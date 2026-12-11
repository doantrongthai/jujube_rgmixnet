import timm

ARCH_NAME = "mobilenetv3_small_075"
DEFAULT_VARIANT = "mobilenetv3_small_075"
MODEL_CONFIGS = {"mobilenetv3_small_075": {"input_size": 224, "params_M": 1.022}}


def build_model(name="mobilenetv3_small_075", num_classes=5, in_channels=3, pretrained=True, **kwargs):
    use_pre = bool(pretrained) and timm.is_model_pretrained("mobilenetv3_small_075")
    if pretrained and not use_pre:
        print(f"[{name}] No ImageNet-1K pretrained weights in timm for 'mobilenetv3_small_075'; training from scratch.")
    model = timm.create_model(
        "mobilenetv3_small_075",
        pretrained=use_pre,
        num_classes=num_classes,
        in_chans=in_channels,
    )
    model.num_classes = num_classes
    return model
