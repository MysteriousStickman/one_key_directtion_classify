import torch
from transformers import AutoProcessor, AutoModel
from PIL import Image
import traceback
import numpy as np
from .base_embed_model import BaseEmbedModel


class Dinov2(BaseEmbedModel):
    def __init__(self, model_path, device="cuda"):
        self.device = device
        self.model = AutoModel.from_pretrained(model_path).to(self.device)
        self.processor = AutoProcessor.from_pretrained(model_path)
        print("model init done")

    def get_embedding(self, img):
        try:
            if isinstance(img , str):
                img = Image.open(img)
            elif isinstance(img, np.ndarray):
                img = Image.fromarray(img)
            else:
                img = None
                raise ValueError
            with torch.no_grad():
                inputs = self.processor(images=img,return_tensors="pt").to(self.device)
                output = self.model(**inputs)
                embedding = output.last_hidden_state.mean(dim=1).cpu().numpy()  # 1, 257, 1024 -> 1, 1024
                embedding = embedding.flatten()
                embedding = embedding / np.linalg.norm(embedding)  # � L2归一化

        except Exception as e:
            embedding = np.random.random((1024))
            traceback.print_exc()
        return embedding

