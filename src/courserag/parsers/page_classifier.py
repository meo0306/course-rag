"""根据原生文本质量和图像占比决定逐页采用 native、ocr 或 hybrid。"""

from __future__ import annotations

import unicodedata
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from courserag.domain.document import BBox, PageParseDecision, canonical_json_bytes, sha256_bytes


class PageClassifierProfile(BaseModel):
    """冻结的路由阈值；相关指纹需包含配置身份，避免跨配置复用分类结果。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(default="p05_balanced_v1", min_length=1, max_length=160)
    min_native_chars: int = Field(default=30, ge=0)
    min_printable_ratio: float = Field(default=0.80, ge=0, le=1)
    max_garbled_ratio: float = Field(default=0.20, ge=0, le=1)
    hybrid_min_image_area_ratio: float = Field(default=0.50, ge=0, le=1)
    hybrid_max_native_text_area_ratio: float = Field(default=0.35, ge=0, le=1)

    @property
    def sha256(self) -> str:
        """为冻结路由阈值计算确定性配置摘要，供分类追踪及阶段身份使用。"""
        return sha256_bytes(canonical_json_bytes(self))


class PageClassificationFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    native_char_count: int = Field(ge=0)
    printable_ratio: float = Field(ge=0, le=1)
    garbled_ratio: float = Field(ge=0, le=1)
    image_area_ratio: float = Field(ge=0, le=1)
    native_text_area_ratio: float = Field(ge=0, le=1)


class PageClassifier:
    def __init__(self, profile: PageClassifierProfile | None = None) -> None:
        """选择逐页路由配置；未显式提供时使用默认阈值。"""
        self.profile = profile or PageClassifierProfile()

    def classify(
        self,
        features: PageClassificationFeatures,
        *,
        force_ocr: bool = False,
    ) -> PageParseDecision:
        """按强制 OCR、缺失/不可靠文本、文字不足、图文混合的优先级匹配首个规则。"""
        profile = self.profile
        reasons: list[str] = []
        rule: Literal[
            "forced_ocr",
            "empty_native_text",
            "unreliable_native_text",
            "insufficient_native_text",
            "mixed_native_text_and_image",
            "reliable_native_text",
        ]
        mode: Literal["native", "ocr", "hybrid"]
        if force_ocr:
            mode = "ocr"
            rule = "forced_ocr"
            reasons.append("forced_ocr")
        elif features.native_char_count == 0:
            mode = "ocr"
            rule = "empty_native_text"
            reasons.append("empty_native_text")
        elif (
            features.printable_ratio < profile.min_printable_ratio
            or features.garbled_ratio > profile.max_garbled_ratio
        ):
            mode = "ocr"
            rule = "unreliable_native_text"
            if features.printable_ratio < profile.min_printable_ratio:
                reasons.append("low_printable_ratio")
            if features.garbled_ratio > profile.max_garbled_ratio:
                reasons.append("high_garbled_ratio")
        elif (
            features.native_char_count < profile.min_native_chars
            and features.image_area_ratio >= profile.hybrid_min_image_area_ratio
        ):
            mode = "ocr"
            rule = "insufficient_native_text"
            reasons.append("insufficient_native_text")
        elif (
            features.native_char_count < profile.min_native_chars * 4
            and features.image_area_ratio >= profile.hybrid_min_image_area_ratio
            and features.native_text_area_ratio <= profile.hybrid_max_native_text_area_ratio
        ):
            mode = "hybrid"
            rule = "mixed_native_text_and_image"
            reasons.append("mixed_native_text_and_image")
        else:
            mode = "native"
            rule = "reliable_native_text"

        return PageParseDecision(
            mode=mode,
            rule=rule,
            reasons=tuple(reasons),
            profile_name=profile.name,
            profile_sha256=profile.sha256,
            metrics={
                "native_char_count": float(features.native_char_count),
                "printable_ratio": features.printable_ratio,
                "garbled_ratio": features.garbled_ratio,
                "image_area_ratio": features.image_area_ratio,
                "native_text_area_ratio": features.native_text_area_ratio,
                "forced_ocr": float(force_ocr),
            },
        )


def extract_page_features(
    text: str,
    *,
    page_width: float,
    page_height: float,
    image_area: float,
    native_text_bboxes: tuple[BBox, ...],
) -> PageClassificationFeatures:
    """统计非空白文字质量及图像、文本框面积占比，作为 native/OCR 路由输入。"""
    non_space = [character for character in text if not character.isspace()]
    native_chars = len(non_space)
    printable_ratio = (
        sum(character.isprintable() for character in non_space) / native_chars
        if native_chars
        else 0.0
    )
    garbled_ratio = (
        sum(_is_garbled_character(character) for character in non_space) / native_chars
        if native_chars
        else 0.0
    )
    page_area = max(1.0, page_width * page_height)
    text_area = sum(_bbox_area(bbox) for bbox in native_text_bboxes)
    return PageClassificationFeatures(
        native_char_count=native_chars,
        printable_ratio=printable_ratio,
        garbled_ratio=garbled_ratio,
        image_area_ratio=min(1.0, max(0.0, image_area / page_area)),
        native_text_area_ratio=min(1.0, max(0.0, text_area / page_area)),
    )


def _bbox_area(bbox: BBox) -> float:
    """计算非负矩形面积，退化或反向边界按零面积处理。"""
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])


def _is_garbled_character(character: str) -> bool:
    """将替换字符及控制、代理、私有或未分配 Unicode 类别视为乱码特征。"""
    if character == "\ufffd":
        return True
    category = unicodedata.category(character)
    return category in {"Cc", "Cs", "Co", "Cn"}


class PageClassifierConfig(BaseModel):
    """通过请求级配置覆盖冻结的分类 Profile，不原地修改共享配置。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    profile: PageClassifierProfile = Field(default_factory=PageClassifierProfile)
    force_ocr: bool = False

    @model_validator(mode="after")
    def validate_force_ocr(self) -> PageClassifierConfig:
        """保留请求级配置的校验扩展入口；当前直接返回已完成字段校验的配置。"""
        return self
