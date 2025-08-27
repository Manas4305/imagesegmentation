
import torchvision.transforms.functional as TF
import random

class SegmentationTransform:
    def __init__(self, resize=(256, 256)):
        self.resize = resize

    def __call__(self, image, mask):
        # Resize
        image = TF.resize(image, self.resize)
        mask = TF.resize(mask, self.resize, interpolation=TF.InterpolationMode.NEAREST)

        # Random horizontal flip
        if random.random() > 0.5:
            image = TF.hflip(image)
            mask = TF.hflip(mask)

        return image, mask
