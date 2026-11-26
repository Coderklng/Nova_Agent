from pydantic_settings import BaseSettings, SettingsConfigDict
import os
from dotenv import load_dotenv

load_dotenv()

class Settings(BaseSettings):
    # Application name and runtime environment (development / production)
    app_name: str = "NovaAI"
    env: str = "development"

    # Host and port the server will run on
    host: str = "0.0.0.0"
    port: int = 8000

    # Allowed frontend URLs for CORS (comma-separated string)
    allowed_origins: str = (
        "http://localhost:3000,http://192.168.1.7:3000"
    )

    # Base URL for the local Ollama server
    ollama_base_url: str = "http://localhost:11434"

    # Maximum number of messages to keep in conversation context
    max_histor_messages: int = 12

    # Load values from .env file and ignore extra undefined env vars
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    api_key : str = os.getenv("api_key") or "sk_kartiksharma@2005"

    @property
    def origin_list(self) -> list[str]:
        # Split bsy comma, trim extra spaces from each URL, and skip empty strings
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]


# Single settings instance to reuse across the entire app
settings = Settings()