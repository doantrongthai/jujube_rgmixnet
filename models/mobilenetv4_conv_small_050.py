import timm

ARCH_NAME = "mobilenetv4_conv_small_050"
DEFAULT_VARIANT = "mobilenetv4_conv_small_050"
MODEL_CONFIGS = {"mobilenetv4_conv_small_050": {"input_size": 224, "params_M": 0.964}}


def build_model(name="mobilenetv4_conv_small_050", num_classes=5, in_channels=3, pretrained=True, **kwargs):
    use_pre = bool(pretrained) and timm.is_model_pretrained("mobilenetv4_conv_small_050")
    if pretrained and not use_pre:
        print(f"[{name}] No ImageNet-1K pretrained weights in timm for 'mobilenetv4_conv_small_050'; training from scratch.")
    model = timm.create_model(
        "mobilenetv4_conv_small_050",
        pretrained=use_pre,
        num_classes=num_classes,
        in_chans=in_channels,
    )
    model.num_classes = num_classes
    return model
