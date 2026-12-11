import timm

ARCH_NAME = "lcnet_035"
DEFAULT_VARIANT = "lcnet_035"
MODEL_CONFIGS = {"lcnet_035": {"input_size": 224, "params_M": 0.370}}


def build_model(name="lcnet_035", num_classes=5, in_channels=3, pretrained=True, **kwargs):
    use_pre = bool(pretrained) and timm.is_model_pretrained("lcnet_035")
    if pretrained and not use_pre:
        print(f"[{name}] No ImageNet-1K pretrained weights in timm for 'lcnet_035'; training from scratch.")
    model = timm.create_model(
        "lcnet_035",
        pretrained=use_pre,
        num_classes=num_classes,
        in_chans=in_channels,
    )
    model.num_classes = num_classes
    return model
