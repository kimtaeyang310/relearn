import torch
from relearn.data.transforms import Geometry
from .common import BaseAdapter


class Adapter(BaseAdapter):
    """Provisional CSV input for MCDD while its official loader is pending."""
    def __getitem__(self, index):
        s = self.source[index]
        if self.split != "train" and not s["mask_valid"]:
            raise ValueError("MCDD 평가 입력에는 유효 마스크가 필요합니다")
        return {"image": self.image(s), "mask": torch.from_numpy(s["mask"].copy()),
                "mask_valid": s["mask_valid"], "label": s["image_label"],
                "path": s["image_path"]}

    def evaluation_sample(self, index):
        sample = self.source[index]
        return self.image(sample), self.source.records[index], Geometry(**sample["geometry"])
