import timm

ARCH_NAME = "mnasnet_small"
DEFAULT_VARIANT = "mnasnet_small"
MODEL_CONFIGS = {"mnasnet_small": {"input_size": 224, "params_M": 0.756}}


def build_model(name="mnasnet_small", num_classes=5, in_channels=3, pretrained=True, **kwargs):
    use_pre = bool(pretrained) and timm.is_model_pretrained("mnasnet_small")
    if pretrained and not use_pre:
        print(f"[{name}] No ImageNet-1K pretrained weights in timm for 'mnasnet_small'; training from scratch.")
    model = timm.create_model(
        "mnasnet_small",
        pretrained=use_pre,
        num_classes=num_classes,
        in_chans=in_channels,
    )
    model.num_classes = num_classes
    return model
