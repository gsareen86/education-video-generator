"""Anchor Image Generator - Creates reference images for visual consistency.

Supports multiple image generation APIs:
- Imagen 4: Uses generate_images() API
- Nano Banana (Gemini 2.5 Flash Image): Uses generate_content() API
- Nano Banana Pro (Gemini 3 Pro Image Preview): Uses generate_content() API

Based on official documentation:
- Imagen: https://ai.google.dev/gemini-api/docs/imagen
- Nano Banana: https://ai.google.dev/gemini-api/docs/image-generation
"""
import asyncio
import os
from pathlib import Path
from typing import Optional
from google import genai
from google.genai import types

from src.config import settings


class AnchorGenerator:
    """Generates anchor/reference images for visual consistency.
    
    Supports Imagen 4, Nano Banana, and Nano Banana Pro models.
    The model is selected based on settings.image_gen_type.
    """
    
    def __init__(self):
        # Set API key in environment
        if settings.google_api_key:
            os.environ["GOOGLE_API_KEY"] = settings.google_api_key
        self.client = genai.Client()
    
    async def generate_image(
        self,
        prompt: str,
        output_path: Path,
        aspect_ratio: Optional[str] = None
    ) -> Optional[str]:
        """Generate a single image using the configured model.
        
        Args:
            prompt: Text description of the image to generate
            output_path: Path where the image will be saved
            aspect_ratio: Aspect ratio (uses config default if not specified)
            
        Returns:
            Path to the saved image, or None if generation failed
        """
        # Use config for aspect ratio if not specified
        if aspect_ratio is None:
            aspect_ratio = settings.image_scene_aspect_ratio
        
        # Route to appropriate generation method based on config
        if settings.image_gen_type == "imagen":
            return await self._generate_with_imagen(prompt, output_path, aspect_ratio)
        else:
            # nano_banana or nano_banana_pro use the same API pattern
            return await self._generate_with_nano_banana(prompt, output_path)
    
    async def _generate_with_imagen(
        self,
        prompt: str,
        output_path: Path,
        aspect_ratio: str
    ) -> Optional[str]:
        """Generate image using Imagen 4 API (generate_images).
        
        Uses: client.models.generate_images()
        """
        try:
            response = await asyncio.to_thread(
                self.client.models.generate_images,
                model=settings.imagen_model,
                prompt=prompt,
                config=types.GenerateImagesConfig(
                    number_of_images=1,
                    aspect_ratio=aspect_ratio,
                    person_generation=settings.person_generation,
                )
            )
            
            if response.generated_images and len(response.generated_images) > 0:
                # Ensure output directory exists
                output_path.parent.mkdir(parents=True, exist_ok=True)
                
                # Save the image
                generated_image = response.generated_images[0]
                await asyncio.to_thread(
                    generated_image.image.save,
                    str(output_path)
                )
                
                return str(output_path)
            
            return None
            
        except Exception as e:
            print(f"Error generating image with Imagen: {e}")
            return None
    
    async def _generate_with_nano_banana(
        self,
        prompt: str,
        output_path: Path
    ) -> Optional[str]:
        """Generate image using Nano Banana API (generate_content).
        
        Uses: client.models.generate_content()
        Works for both Nano Banana (gemini-2.5-flash-image) and 
        Nano Banana Pro (gemini-3-pro-image-preview).
        """
        try:
            # Get the appropriate model name
            model = settings.get_image_model()
            
            # Nano Banana uses generate_content API
            response = await asyncio.to_thread(
                self.client.models.generate_content,
                model=model,
                contents=[prompt],
            )
            
            # Process response - look for image in parts
            if response and hasattr(response, 'parts'):
                for part in response.parts:
                    if hasattr(part, 'inline_data') and part.inline_data is not None:
                        # Ensure output directory exists
                        output_path.parent.mkdir(parents=True, exist_ok=True)
                        
                        # Save the image using the as_image() method
                        image = part.as_image()
                        await asyncio.to_thread(
                            image.save,
                            str(output_path)
                        )
                        
                        return str(output_path)
            
            return None
            
        except Exception as e:
            print(f"Error generating image with Nano Banana: {e}")
            return None
    
    async def generate_all_anchors(
        self,
        video_script,
        output_dir: Path
    ) -> dict:
        """Generate all anchor images for a video script.
        
        Args:
            video_script: VideoScript object with anchor prompts
            output_dir: Directory to save generated images
            
        Returns:
            Dictionary mapping anchor types to file paths
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        anchors = {}
        
        print(f"Using image generation type: {settings.image_gen_type}")
        print(f"Model: {settings.get_image_model()}")
        
        # Generate character anchor
        try:
            character_path = output_dir / "character_anchor.png"
            result = await self.generate_image(
                prompt=video_script.character_anchor_prompt,
                output_path=character_path,
                aspect_ratio=settings.image_character_aspect_ratio
            )
            if result:
                anchors["character"] = result
                print(f"Generated character anchor: {result}")
        except Exception as e:
            print(f"Failed to generate character anchor: {e}")
        
        # Generate setting anchor
        try:
            setting_path = output_dir / "setting_anchor.png"
            result = await self.generate_image(
                prompt=video_script.setting_anchor_prompt,
                output_path=setting_path,
                aspect_ratio=settings.image_scene_aspect_ratio
            )
            if result:
                anchors["setting"] = result
                print(f"Generated setting anchor: {result}")
        except Exception as e:
            print(f"Failed to generate setting anchor: {e}")
        
        # Generate scene-specific anchors
        for scene_prompt in video_script.scene_prompts:
            try:
                scene_path = output_dir / f"scene_{scene_prompt.scene_number}_anchor.png"
                result = await self.generate_image(
                    prompt=scene_prompt.anchor_image_prompt,
                    output_path=scene_path,
                    aspect_ratio=settings.video_aspect_ratio
                )
                if result:
                    anchors[f"scene_{scene_prompt.scene_number}"] = result
                    print(f"Generated scene {scene_prompt.scene_number} anchor: {result}")
            except Exception as e:
                print(f"Failed to generate anchor for scene {scene_prompt.scene_number}: {e}")
        
        return anchors
