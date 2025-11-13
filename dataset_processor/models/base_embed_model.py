from abc import ABC, abstractmethod

class BaseEmbedModel(ABC):
    def __call__(self, img):
        return self.get_embedding(img)

    @abstractmethod
    def get_embedding(self, img):
        raise NotImplementedError