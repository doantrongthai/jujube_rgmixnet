import timm

ARCH_NAME = "mobilenetv2_050"
DEFAULT_VARIANT = "mobilenetv2_050"
MODEL_CONFIGS = {"mobilenetv2_050": {"input_size": 224, "params_M": 0.694}}


def build_model(name="mobilenetv2_050", num_classes=5, in_channels=3, pretrained=True, **kwargs):
    use_pre = bool(pretrained) and timm.is_model_pretrained("mobilenetv2_050")
    if pretrained and not use_pre:
        print(f"[{name}] No ImageNet-1K pretrained weights in timm for 'mobilenetv2_050'; training from scratch.")
    model = timm.create_model(
        "mobilenetv2_050",
        pretrained=use_pre,
        num_classes=num_classes,
        in_chans=in_channels,
    )
    model.num_classes = num_classes
    return model
