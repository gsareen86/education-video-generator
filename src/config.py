"""Configuration management for Math Video Generator.

All model names, API configurations, and settings are centralized here for easy maintenance.
"""
import os
from pathlib import Path
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

load_dotenv()


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # ==================== API Keys ====================
    google_api_key: str = os.getenv("GOOGLE_API_KEY", "")
    
    # ==================== Model Names ====================
    # Prompt generation model (for agents)
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    
    # Image generation model type
    # Options: "imagen", "nano_banana", "nano_banana_pro"
    image_gen_type: str = os.getenv("IMAGE_GEN_TYPE", "nano_banana")
    
    # Specific model names for each type (can be overridden)
    # Imagen models: imagen-4.0-generate-001, imagen-4.0-fast-generate-001, imagen-4.0-ultra-generate-001
    imagen_model: str = os.getenv("IMAGEN_MODEL", "imagen-4.0-generate-001")
    
    # Nano Banana model (Gemini 2.5 Flash Image)
    nano_banana_model: str = os.getenv("NANO_BANANA_MODEL", "gemini-2.5-flash-image")
    
    # Nano Banana Pro model (Gemini 3 Pro Image Preview)
    nano_banana_pro_model: str = os.getenv("NANO_BANANA_PRO_MODEL", "gemini-3-pro-image-preview")
    
    # Video generation model
    # Options: veo-3.1-generate-preview, veo-3.1-fast-generate-preview, veo-3.0-generate-001
    veo_model: str = os.getenv("VEO_MODEL", "veo-3.1-generate-preview")
    
    # ==================== Video Settings ====================
    # Maximum number of scenes per video
    max_scenes: int = int(os.getenv("MAX_SCENES", "4"))
    
    # Video resolution (720p or 1080p)
    video_resolution: str = os.getenv("VIDEO_RESOLUTION", "720p")
    
    # Video aspect ratio (16:9 or 9:16)
    video_aspect_ratio: str = os.getenv("VIDEO_ASPECT_RATIO", "16:9")
    
    # Default video duration per scene (4, 6, or 8 seconds)
    video_duration_seconds: int = int(os.getenv("VIDEO_DURATION_SECONDS", "8"))
    
    # ==================== Image Settings ====================
    # Aspect ratio for character anchor images
    image_character_aspect_ratio: str = os.getenv("IMAGE_CHARACTER_ASPECT_RATIO", "1:1")
    
    # Aspect ratio for setting/scene anchor images
    image_scene_aspect_ratio: str = os.getenv("IMAGE_SCENE_ASPECT_RATIO", "16:9")
    
    # ==================== Generation Settings ====================
    # Person generation setting for Veo/Imagen
    # Veo options: allow_all, allow_adult, dont_allow
    # Imagen options: allow_adult, dont_allow (allow_all NOT supported)
    person_generation: str = os.getenv("PERSON_GENERATION", "allow_adult")
    
    # ==================== Paths ====================
    output_dir: Path = Path(os.getenv("OUTPUT_DIR", "./output"))
    
    # ==================== Style Settings ====================
    # Character style (AI decides but keeps cartoon style)
    character_style: str = os.getenv("CHARACTER_STYLE", "cartoon")
    
    # Narration style
    narration_style: str = os.getenv("NARRATION_STYLE", "fun_storytelling")
    
    def get_image_model(self) -> str:
        """Get the appropriate image model based on image_gen_type."""
        if self.image_gen_type == "imagen":
            return self.imagen_model
        elif self.image_gen_type == "nano_banana_pro":
            return self.nano_banana_pro_model
        else:  # Default to nano_banana
            return self.nano_banana_model
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()

# Ensure output directory exists
settings.output_dir.mkdir(parents=True, exist_ok=True)
