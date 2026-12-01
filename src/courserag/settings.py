"""运行配置；外部能力默认关闭，启用时需提供相应 Provider 与模型参数。"""

from __future__ import annotations

from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """环境变量及 .env 提供模型适配参数；SecretStr 避免常规表示直接输出凭据。"""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    COURSERAG_ARTIFACT_DIR: str = "storage/courserag"
    COURSERAG_EMBEDDING_PROVIDER: str = "disabled"
    COURSERAG_EMBEDDING_MODEL_PATH: str | None = None
    COURSERAG_EMBEDDING_MODEL: str | None = None
    COURSERAG_EMBEDDING_MODEL_BUNDLE_SHA256: str | None = None
    COURSERAG_EMBEDDING_WEIGHTS_SHA256: str | None = None
    COURSERAG_EMBEDDING_DEVICE: str = "cpu"
    COURSERAG_EMBEDDING_DTYPE: str = "float32"
    COURSERAG_EMBEDDING_MAX_LENGTH: int = 8192
    COURSERAG_EMBEDDING_LOCAL_BATCH_SIZE: int = 8
    COURSERAG_EMBEDDING_QUERY_PROMPT_NAME: str | None = None
    COURSERAG_EMBEDDING_BASE_URL: str | None = None
    COURSERAG_EMBEDDING_API_KEY: SecretStr | None = None
    COURSERAG_EMBEDDING_TIMEOUT_SECONDS: float = 30

    COURSERAG_KP_PROVIDER: str = "disabled"
    COURSERAG_KP_MODEL: str | None = None
    COURSERAG_KP_BASE_URL: str | None = None
    COURSERAG_KP_API_KEY: SecretStr | None = None
    COURSERAG_KP_TIMEOUT_SECONDS: float = 120
    COURSERAG_KP_STRUCTURED_OUTPUT_METHOD: Literal["json_mode", "function_calling"] = "json_mode"
    # 通用兼容端点配置；是否回退使用这些值由具体 Provider 装配逻辑决定。
    COMPATIBLE_MODEL: str | None = None
    COMPATIBLE_BASE_URL: str | None = None
    COMPATIBLE_API_KEY: SecretStr | None = None


settings = Settings()
