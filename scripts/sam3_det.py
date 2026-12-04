"""SAM 3 text-prompted detector: one call per phrase, boxes in pixel xyxy."""
import torch


class Sam3:
    def __init__(self, hub_id, device, imgsz):
        from transformers import Sam3Processor, Sam3Model
        self.processor = Sam3Processor.from_pretrained(hub_id)
        self.model = Sam3Model.from_pretrained(hub_id).to(device).eval()
        self.device = device       # imgsz unused: SAM 3 resizes itself

    @torch.no_grad()
    def __call__(self, img, prompt, threshold):
        boxes, scores = [], []
        for phrase in [c.strip() for c in prompt.split('.') if c.strip()]:
            inputs = self.processor(images=img, text=phrase, return_tensors='pt').to(self.device)
            out = self.model(**inputs)
            r = self.processor.post_process_instance_segmentation(
                out, threshold=threshold, mask_threshold=0.5,
                target_sizes=inputs.get('original_sizes').tolist())[0]
            boxes += r['boxes'].tolist(); scores += r['scores'].tolist()
        return boxes, scores
