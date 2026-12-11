import timm

ARCH_NAME = "starnet_s100"
DEFAULT_VARIANT = "starnet_s100"
MODEL_CONFIGS = {"starnet_s100": {"input_size": 224, "params_M": 0.883}}


def build_model(name="starnet_s100", num_classes=5, in_channels=3, pretrained=True, **kwargs):
    use_pre = bool(pretrained) and timm.is_model_pretrained("starnet_s100")
    if pretrained and not use_pre:
        print(f"[{name}] No ImageNet-1K pretrained weights in timm for 'starnet_s100'; training from scratch.")
    model = timm.create_model(
        "starnet_s100",
        pretrained=use_pre,
        num_classes=num_classes,
        in_chans=in_channels,
    )
    model.num_classes = num_classes
    return model
