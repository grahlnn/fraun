import io
import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import islice

import numpy as np

MODEL = "unsloth/embeddinggemma-2"


def frames(media):
    from PIL import Image

    refs = media[:4]
    result = []
    for i, ref in enumerate(refs):
        path = ref["path"]
        if ref["kind"] == "image":
            with Image.open(path) as image:
                result.append(image.convert("RGB"))
        elif ref["kind"] == "video":
            duration = float(
                subprocess.check_output(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-show_entries",
                        "format=duration",
                        "-of",
                        "csv=p=0",
                        path,
                    ],
                    timeout=30,
                )
            )
            remaining = refs[i:]
            videos = sum(item["kind"] == "video" for item in remaining)
            count = 1 + (4 - len(result) - len(remaining)) // videos
            for j in range(count):
                data = subprocess.check_output(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-ss",
                        str(duration * (j + 0.5) / count),
                        "-i",
                        path,
                        "-frames:v",
                        "1",
                        "-f",
                        "image2pipe",
                        "-vcodec",
                        "png",
                        "-",
                    ],
                    timeout=60,
                )
                with Image.open(io.BytesIO(data)) as image:
                    result.append(image.convert("RGB"))
        else:
            raise ValueError("expected image or video")
    return result


class Encoder:
    def __init__(self, device=None, model=MODEL, text_only=False):
        import torch
        from transformers import AutoConfig, AutoModel, AutoProcessor

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        self.processor = AutoProcessor.from_pretrained(model)
        config = AutoConfig.from_pretrained(model)
        config.audio_config = None
        if text_only:
            config.vision_config = None
        self.model = (
            AutoModel.from_pretrained(
                model, config=config, dtype=self.dtype, attn_implementation="sdpa"
            )
            .to(self.device)
            .eval()
        )

    def _encode(self, texts, images=None):
        import torch

        inputs = self.processor(
            text=texts, images=images, padding=True, return_tensors="pt"
        )
        inputs = {
            k: v.to(self.device, dtype=self.dtype if v.is_floating_point() else v.dtype)
            for k, v in inputs.items()
        }
        with torch.inference_mode():
            hidden = self.model(**inputs).last_hidden_state.float()
            mask = inputs["attention_mask"].unsqueeze(-1)
            vectors = torch.nn.functional.normalize(
                (hidden * mask).sum(1) / mask.sum(1)
            )
            return vectors.cpu().numpy()

    def clean(self, text):
        for key in ("image_token", "video_token", "audio_token"):
            token = getattr(self.processor, key, None)
            if token:
                text = text.replace(token, "")
        return text

    def queries(self, texts):
        return self._encode(
            ["task: search result | query: " + self.clean(t) for t in texts]
        )

    def encode(self, docs):
        images = [frames(d.get("media", [])) for d in docs]
        texts = [
            "title: none | text: "
            + self.clean(d.get("text", ""))
            + "\n<|image|>" * len(group)
            for d, group in zip(docs, images)
        ]
        return self._encode(texts, images if any(images) else None)


def batches(documents, encoders, batch_size):
    if batch_size < 1 or not encoders:
        raise ValueError("empty batch or device list")
    it = iter(documents)
    with ThreadPoolExecutor(len(encoders)) as pool:
        while docs := list(islice(it, len(encoders) * batch_size)):
            groups = [docs[i : i + batch_size] for i in range(0, len(docs), batch_size)]
            jobs = [pool.submit(e.encode, g) for e, g in zip(encoders, groups)]
            yield docs, np.concatenate([j.result() for j in jobs])
