from dataclasses import dataclass


@dataclass
class ModelConfig:
    name: str = "ministral-3:8b-cloud"
    temperature: float = 0.0
    top_p: float = 0.9
    num_ctx: int = 8192

    def to_options(self) -> dict:
        return {
            "temperature": self.temperature,
            "top_p": self.top_p if self.temperature > 0.0 else 1.0,
            "num_ctx": self.num_ctx,
        }
