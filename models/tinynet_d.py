import timm

ARCH_NAME = "tinynet_d"
DEFAULT_VARIANT = "tinynet_d"
MODEL_CONFIGS = {"tinynet_d": {"input_size": 224, "params_M": 1.064}}


def build_model(name="tinynet_d", num_classes=5, in_channels=3, pretrained=True, **kwargs):
    use_pre = bool(pretrained) and timm.is_model_pretrained("tinynet_d")
    if pretrained and not use_pre:
        print(f"[{name}] No ImageNet-1K pretrained weights in timm for 'tinynet_d'; training from scratch.")
    model = timm.create_model(
        "tinynet_d",
        pretrained=use_pre,
        num_classes=num_classes,
        in_chans=in_channels,
    )
    model.num_classes = num_classes
    return model
