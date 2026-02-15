"""
VLM annotation pipeline for SemSLAM.

Models:
    Moondream2  (vikhyatk/moondream2, revision 2025-01-09)  ~0.8 GB VRAM
    CLIP ViT-B/32 via open_clip_torch                       ~0.4 GB VRAM

Both models are loaded once at construction and kept resident in memory for
the full mapping phase. Peak VRAM during mapping: ~1.2 GB (safe on 4 GB card).

Install deps:
    pip install "transformers==4.47.0" accelerate open_clip_torch pyvips Pillow
    NOTE: transformers 5.x breaks Moondream2 (all_tied_weights_keys API change).
          Pin to 4.47.0.
"""

import logging
from typing import Tuple

import numpy as np

logger = logging.getLogger(__name__)

MOONDREAM_REPO = "vikhyatk/moondream2"
MOONDREAM_REVISION = "2025-01-09"
CLIP_MODEL = "ViT-B-32"
CLIP_PRETRAINED = "openai"
EMBED_DIM = 512  # CLIP ViT-B/32 output dimension

# Caption prompt — instructs Moondream to focus on objects and scene details
# relevant for semantic navigation queries.
CAPTION_PROMPT = (
    "Describe what you see in this image. Focus on: objects present, "
    "their colors and materials, spatial arrangement, and any notable "
    "features like signage, containers, or equipment. Be concise."
)


class VLMAnnotator:
    """
    Loads Moondream2 and CLIP ViT-B/32, exposes a simple annotate() method.

    Thread safety: all inference methods release the GIL via torch operations.
    The caller (semantic_mapper.py) runs this from a single worker thread, so
    no explicit locking is needed.
    """

    # Minimum free VRAM (GB) required to run both models on GPU.
    # Moondream2 float16 ~1.0 GB + CLIP ~0.4 GB + headroom = 1.8 GB.
    MIN_FREE_VRAM_GB = 1.8

    @staticmethod
    def _pick_device(torch) -> str:
        """
        Choose 'cuda' if enough VRAM is free, otherwise fall back to 'cpu'.

        Gazebo uses ~2 GB VRAM for rendering, so on a 4 GB card there is
        typically not enough headroom to also run Moondream2 on GPU.
        CPU inference is slower (~5–10 s/keyframe) but works fine with 16 GB RAM.
        """
        if not torch.cuda.is_available():
            return "cpu"
        free_bytes, _ = torch.cuda.mem_get_info(0)
        free_gb = free_bytes / (1024 ** 3)
        if free_gb >= VLMAnnotator.MIN_FREE_VRAM_GB:
            logger.info(f"GPU has {free_gb:.1f} GB free — using CUDA")
            return "cuda"
        logger.warning(
            f"GPU only has {free_gb:.1f} GB free (need {VLMAnnotator.MIN_FREE_VRAM_GB} GB). "
            "Falling back to CPU for VLM inference."
        )
        return "cpu"

    def __init__(self, device: str = None):
        import torch  # local import — only required when VLM is actually used

        if device is None:
            device = self._pick_device(torch)
        self._device = torch.device(device)

        logger.info(f"VLMAnnotator using device: {self._device}")
        self._torch = torch

        self._load_moondream()
        self._load_clip()

        logger.info("VLMAnnotator ready")

    # ── Model loading ────────────────────────────────────────────────────────

    def _load_moondream(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        logger.info(f"Loading Moondream2 ({MOONDREAM_REVISION}) — first run downloads ~1.7 GB...")
        dtype = self._torch.float16 if self._device.type == "cuda" else self._torch.float32

        self._md_model = AutoModelForCausalLM.from_pretrained(
            MOONDREAM_REPO,
            revision=MOONDREAM_REVISION,
            trust_remote_code=True,
            torch_dtype=dtype,
        ).to(self._device)
        self._md_model.eval()

        self._md_tokenizer = AutoTokenizer.from_pretrained(
            MOONDREAM_REPO,
            revision=MOONDREAM_REVISION,
        )
        logger.info("Moondream2 loaded")

    def _load_clip(self):
        import open_clip

        logger.info(f"Loading CLIP {CLIP_MODEL} ({CLIP_PRETRAINED})...")
        self._clip_model, _, self._clip_preprocess = open_clip.create_model_and_transforms(
            CLIP_MODEL, pretrained=CLIP_PRETRAINED
        )
        self._clip_model = self._clip_model.to(self._device)
        self._clip_model.eval()
        self._clip_tokenizer = open_clip.get_tokenizer(CLIP_MODEL)
        logger.info("CLIP loaded")

    # ── Public API ───────────────────────────────────────────────────────────

    def caption(self, pil_image) -> str:
        """
        Generate a scene description using Moondream2.

        Args:
            pil_image: PIL.Image.Image (RGB)

        Returns:
            Caption string, stripped of leading/trailing whitespace.
        """
        with self._torch.no_grad():
            enc = self._md_model.encode_image(pil_image)
            answer = self._md_model.answer_question(enc, CAPTION_PROMPT, self._md_tokenizer)
        return answer.strip()

    def embed_text(self, text: str) -> np.ndarray:
        """
        CLIP text embedding, L2-normalised.

        Returns:
            float32 ndarray of shape (512,)
        """
        tokens = self._clip_tokenizer([text]).to(self._device)
        with self._torch.no_grad():
            features = self._clip_model.encode_text(tokens)
            features = features / features.norm(dim=-1, keepdim=True)
        return features.cpu().float().numpy().squeeze()

    def embed_image(self, pil_image) -> np.ndarray:
        """
        CLIP image embedding, L2-normalised.

        Returns:
            float32 ndarray of shape (512,)
        """
        img_tensor = self._clip_preprocess(pil_image).unsqueeze(0).to(self._device)
        with self._torch.no_grad():
            features = self._clip_model.encode_image(img_tensor)
            features = features / features.norm(dim=-1, keepdim=True)
        return features.cpu().float().numpy().squeeze()

    def annotate(self, pil_image) -> Tuple[str, np.ndarray, np.ndarray]:
        """
        Full annotation pipeline for one keyframe.

        Runs Moondream2 (caption) then CLIP (text + image embeddings).
        Typical latency: ~1-3 s on GPU, ~5-10 s on CPU.

        Returns:
            caption    (str):      Moondream2 scene description
            text_embed (ndarray):  CLIP text embedding of caption  (512,) float32
            image_embed (ndarray): CLIP image embedding             (512,) float32
        """
        cap = self.caption(pil_image)
        text_embed = self.embed_text(cap)
        image_embed = self.embed_image(pil_image)
        return cap, text_embed, image_embed

    def cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Dot product of two already-normalised vectors == cosine similarity."""
        return float(np.dot(a.ravel(), b.ravel()))
