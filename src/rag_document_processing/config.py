from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    hf_apikey: str =Field(validation_alias="HF_APIKEY")
    groq_api_key: str = Field(validation_alias="GROQ_API_KEY")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
    )

settings = Settings()