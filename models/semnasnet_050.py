import timm

ARCH_NAME = "semnasnet_050"
DEFAULT_VARIANT = "semnasnet_050"
MODEL_CONFIGS = {"semnasnet_050": {"input_size": 224, "params_M": 0.807}}


def build_model(name="semnasnet_050", num_classes=5, in_channels=3, pretrained=True, **kwargs):
    use_pre = bool(pretrained) and timm.is_model_pretrained("semnasnet_050")
    if pretrained and not use_pre:
        print(f"[{name}] No ImageNet-1K pretrained weights in timm for 'semnasnet_050'; training from scratch.")
    model = timm.create_model(
        "semnasnet_050",
        pretrained=use_pre,
        num_classes=num_classes,
        in_chans=in_channels,
    )
    model.num_classes = num_classes
    return model
