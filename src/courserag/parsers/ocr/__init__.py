"""逐页 OCR 的引擎协议、运行配置与结果契约。"""

from courserag.parsers.ocr.providers import (
    PaddleOCRAdapter,
    RapidOCRAdapter,
    SubprocessOCRAdapter,
    TesseractAdapter,
)
from courserag.parsers.ocr.types import (
    OCRImageInput,
    OCRPageResult,
    OCRProvider,
    OCRProviderProfile,
    OCRRegionResult,
    OCRWarning,
)

__all__ = [
    "OCRImageInput",
    "OCRPageResult",
    "OCRProvider",
    "OCRProviderProfile",
    "OCRRegionResult",
    "OCRWarning",
    "PaddleOCRAdapter",
    "RapidOCRAdapter",
    "SubprocessOCRAdapter",
    "TesseractAdapter",
]
