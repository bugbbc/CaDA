import os
from typing import List, Optional, Union

import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration


class BlipCaptioner:
    """
    一个简单的 BLIP caption baseline 封装。

    当前功能：
    1. 单张图片生成 caption
    2. 多张图片批量生成 caption
    3. 支持 conditional / unconditional caption

    后续可扩展：
    - 返回 token-level logprob
    - 输出 hidden states
    - 接 causal scorer 做 patch masking
    """

    def __init__(
        self,
        model_name: str = "Salesforce/blip-image-captioning-base",
        device: Optional[str] = None,
        use_fp16: bool = True,
    ):
        """
        Args:
            model_name: HuggingFace BLIP 模型名
            device: "cuda", "cpu"，默认自动选择
            use_fp16: 在 CUDA 上是否使用 float16
        """
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.use_fp16 = use_fp16 and self.device.startswith("cuda")

        print(f"[INFO] Loading BLIP model: {self.model_name}")
        print(f"[INFO] Using device: {self.device}")

        self.processor = BlipProcessor.from_pretrained(self.model_name)

        # 这里先用最稳妥的方式加载
        if self.use_fp16:
            self.model = BlipForConditionalGeneration.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16,
            )
        else:
            self.model = BlipForConditionalGeneration.from_pretrained(
                self.model_name
            )

        self.model.to(self.device)
        self.model.eval()

        print("[INFO] BLIP model loaded successfully.")

    @staticmethod
    def _load_image(image: Union[str, Image.Image]) -> Image.Image:
        """
        支持传入图片路径或 PIL.Image
        """
        if isinstance(image, Image.Image):
            return image.convert("RGB")

        if isinstance(image, str):
            if not os.path.exists(image):
                raise FileNotFoundError(f"Image not found: {image}")
            return Image.open(image).convert("RGB")

        raise TypeError("image must be a file path or PIL.Image.Image")

    def caption_image(
        self,
        image: Union[str, Image.Image],
        prompt: Optional[str] = None,
        max_new_tokens: int = 30,
        num_beams: int = 5,
    ) -> str:
        """
        对单张图片生成 caption

        Args:
            image: 图片路径或 PIL.Image
            prompt: 可选文本提示；None 表示 unconditional caption
            max_new_tokens: 最大生成长度
            num_beams: beam search 参数

        Returns:
            caption: 生成的描述文本
        """
        pil_image = self._load_image(image)

        if prompt is None:
            inputs = self.processor(images=pil_image, return_tensors="pt")
        else:
            inputs = self.processor(images=pil_image, text=prompt, return_tensors="pt")

        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # fp16 时，pixel_values 转半精度更稳
        if self.use_fp16 and "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].half()

        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
            )

        caption = self.processor.decode(
            generated_ids[0],
            skip_special_tokens=True
        ).strip()

        return caption

    def caption_images(
        self,
        image_list: List[Union[str, Image.Image]],
        prompt: Optional[str] = None,
        max_new_tokens: int = 30,
        num_beams: int = 5,
        batch_size: int = 8,
    ) -> List[str]:
        """
        对多张图片批量生成 caption

        Args:
            image_list: 图片路径列表或 PIL.Image 列表
            prompt: 可选统一 prompt
            max_new_tokens: 最大生成长度
            num_beams: beam search 参数
            batch_size: 批大小

        Returns:
            captions: caption 列表
        """
        captions = []

        for start_idx in range(0, len(image_list), batch_size):
            batch_images = image_list[start_idx:start_idx + batch_size]
            pil_images = [self._load_image(img) for img in batch_images]

            if prompt is None:
                inputs = self.processor(images=pil_images, return_tensors="pt", padding=True)
            else:
                texts = [prompt] * len(pil_images)
                inputs = self.processor(images=pil_images, text=texts, return_tensors="pt", padding=True)

            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            if self.use_fp16 and "pixel_values" in inputs:
                inputs["pixel_values"] = inputs["pixel_values"].half()

            with torch.no_grad():
                generated_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    num_beams=num_beams,
                )

            batch_captions = self.processor.batch_decode(
                generated_ids,
                skip_special_tokens=True
            )
            batch_captions = [cap.strip() for cap in batch_captions]
            captions.extend(batch_captions)

            print(
                f"[INFO] Processed {min(start_idx + batch_size, len(image_list))}/{len(image_list)} images"
            )

        return captions


if __name__ == "__main__":
    """
    直接测试用：
    python models/blip_baseline.py
    """
    test_image = "/data/nvme0/htxia/CaDA/coco/images/val2017/000000000139.jpg" # 改成你自己的图片路径

    captioner = BlipCaptioner(
        model_name="Salesforce/blip-image-captioning-base"
    )

    try:
        result = captioner.caption_image(test_image)
        print(f"[RESULT] {result}")
    except Exception as e:
        print(f"[ERROR] {e}")