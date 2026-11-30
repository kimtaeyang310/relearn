import torch
from .common import BaseAdapter


class Adapter(BaseAdapter):
    """HVQ-Trans custom_dataset keys, without its hardcoded MVTec class list."""

    def __init__(self, manifest, split, augment=False):
        super().__init__(manifest, split, augment)
        self.item_ids = manifest.config.get("hvq_item_ids")
        if self.item_ids is not None:
            items = {record.item for record in manifest.records}
            if (not isinstance(self.item_ids, dict) or self.item_ids.keys() != items
                    or any(type(value) is not int for value in self.item_ids.values())
                    or set(self.item_ids.values()) != set(range(len(items)))):
                raise ValueError("hvq_item_ids는 CSV 전체 품목을 0부터 연속된 고유 정수에 매핑해야 합니다")

    def item_id(self, sample):
        if self.item_ids is None:
            return super().item_id(sample)
        return self.item_ids[sample["item"]]

    def __getitem__(self, index):
        s = self.source[index]
        if self.split != "train" and not s["mask_valid"]:
            raise ValueError("HVQ-Trans 평가에는 유효 마스크가 필요합니다. 마스크 누락을 정상 GT로 대체하지 않습니다")
        return {"image": self.image(s), "mask": torch.from_numpy(s["mask"].copy()),
                "mask_valid": s["mask_valid"], "label": s["image_label"],
                "clsname": s["item"], "clslabel": self.item_id(s), "filename": s["image_path"],
                "height": s["geometry"]["original_height"], "width": s["geometry"]["original_width"]}
