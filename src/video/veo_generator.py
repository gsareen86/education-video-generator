"""Veo 3 Video Generator - Handles video generation using Google's Veo 3.1 API.

Based on official documentation: https://ai.google.dev/gemini-api/docs/video
"""
import asyncio
import os
import time
from pathlib import Path
from typing import Optional, Callable, List
from google import genai
from google.genai import types

from src.config import settings
from src.agents.visual_script_writer import VeoScenePrompt


class VideoGenerationProgress:
    """Track progress of video generation."""
    def __init__(self, scene_number: int, total_scenes: int):
        self.scene_number = scene_number
        self.total_scenes = total_scenes
        self.status = "pending"
        self.progress_percent = 0
        self.message = ""


class VeoGenerator:
    """Generates videos using Google's Veo 3.1 API.
    
    Supports:
    - Text-to-video generation with native audio
    - Image-to-video generation (using image as first frame)
    - Reference images for character/asset consistency
    """
    
    def __init__(self):
        # Client reads GOOGLE_API_KEY from environment automatically
        # Or we can pass it explicitly
        if settings.google_api_key:
            os.environ["GOOGLE_API_KEY"] = settings.google_api_key
        self.client = genai.Client()
    
    async def generate_video(
        self,
        scene_prompt: VeoScenePrompt,
        output_path: Path,
        reference_image_path: Optional[str] = None,
        reference_images: Optional[List[str]] = None,
        progress_callback: Optional[Callable] = None
    ) -> Path:
        """Generate a video for a single scene using Veo 3.1.
        
        Args:
            scene_prompt: The Veo scene prompt with video_prompt and settings
            output_path: Where to save the generated video
            reference_image_path: Optional path to image for image-to-video mode
            reference_images: Optional list of paths for reference images (up to 3)
            progress_callback: Optional callback for progress updates
            
        Returns:
            Path to the generated video file
        """
        
        try:
            if progress_callback:
                progress_callback(f"Starting video generation for Scene {scene_prompt.scene_number}...")
            
            # Build the generation config using official API pattern
            config = types.GenerateVideosConfig(
                aspect_ratio=settings.video_aspect_ratio,  # From config
                person_generation=settings.person_generation,  # From config
                negative_prompt=scene_prompt.negative_prompt if scene_prompt.negative_prompt else None,
            )
            
            # Prepare the API call arguments
            generate_kwargs = {
                "model": settings.veo_model,
                "prompt": scene_prompt.video_prompt,
                "config": config,
            }
            
            # Option 1: Image-to-video (image as first frame)
            if reference_image_path and Path(reference_image_path).exists():
                if progress_callback:
                    progress_callback(f"Using image as first frame for Scene {scene_prompt.scene_number}")
                
                # Read the image file
                with open(reference_image_path, "rb") as f:
                    image_bytes = f.read()
                
                # Determine mime type
                ext = Path(reference_image_path).suffix.lower()
                mime_type = "image/png" if ext == ".png" else "image/jpeg"
                
                generate_kwargs["image"] = types.Image(
                    image_bytes=image_bytes,
                    mime_type=mime_type
                )
            
            # Option 2: Reference images for asset/character consistency (Veo 3.1)
            elif reference_images and len(reference_images) > 0:
                if progress_callback:
                    progress_callback(f"Using {len(reference_images)} reference images for Scene {scene_prompt.scene_number}")
                
                ref_image_list = []
                for ref_path in reference_images[:3]:  # Max 3 reference images
                    if Path(ref_path).exists():
                        with open(ref_path, "rb") as f:
                            ref_bytes = f.read()
                        
                        ext = Path(ref_path).suffix.lower()
                        mime_type = "image/png" if ext == ".png" else "image/jpeg"
                        
                        ref_image_list.append(
                            types.VideoGenerationReferenceImage(
                                image=types.Image(
                                    image_bytes=ref_bytes,
                                    mime_type=mime_type
                                ),
                                reference_type="asset"  # Use "asset" for characters/objects
                            )
                        )
                
                if ref_image_list:
                    # Update config with reference images
                    config = types.GenerateVideosConfig(
                        aspect_ratio=settings.video_aspect_ratio,
                        person_generation="allow_all",
                        negative_prompt=scene_prompt.negative_prompt if scene_prompt.negative_prompt else None,
                        reference_images=ref_image_list,
                    )
                    generate_kwargs["config"] = config
            
            # Make the API call (synchronous, wrapped in asyncio)
            operation = await asyncio.to_thread(
                self.client.models.generate_videos,
                **generate_kwargs
            )
            
            # Poll for completion (as per official docs)
            poll_count = 0
            max_polls = 36  # ~6 minutes max (official docs say max 6 min during peak)
            
            while not operation.done and poll_count < max_polls:
                poll_count += 1
                progress_percent = min(95, int((poll_count / max_polls) * 95))
                
                if progress_callback:
                    progress_callback(
                        f"Generating Scene {scene_prompt.scene_number}... {progress_percent}% "
                        f"(waiting {poll_count * 10}s)"
                    )
                
                await asyncio.sleep(10)  # Poll every 10 seconds as per docs
                
                operation = await asyncio.to_thread(
                    self.client.operations.get,
                    operation
                )
            
            if not operation.done:
                raise TimeoutError(f"Video generation timed out for Scene {scene_prompt.scene_number}")
            
            # Check for errors in operation
            if hasattr(operation, 'error') and operation.error:
                raise Exception(f"Video generation failed: {operation.error}")
            
            # Download the generated video (as per official docs)
            if progress_callback:
                progress_callback(f"Downloading Scene {scene_prompt.scene_number}...")
            
            generated_video = operation.response.generated_videos[0]
            
            # Download the video file
            await asyncio.to_thread(
                self.client.files.download,
                file=generated_video.video
            )
            
            # Ensure output directory exists
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Save the video using the official API pattern
            await asyncio.to_thread(
                generated_video.video.save,
                str(output_path)
            )
            
            if progress_callback:
                progress_callback(f"Scene {scene_prompt.scene_number} complete!")
            
            return output_path
            
        except Exception as e:
            if progress_callback:
                progress_callback(f"Error in Scene {scene_prompt.scene_number}: {str(e)}")
            raise
    
    async def generate_all_videos(
        self,
        video_script,
        output_dir: Path,
        anchor_images: Optional[dict] = None,
        progress_callback: Optional[Callable] = None
    ) -> list[Path]:
        """Generate videos for all scenes in the script.
        
        Args:
            video_script: VideoScript object with scene_prompts
            output_dir: Directory to save generated videos
            anchor_images: Dict of anchor images keyed by scene number
            progress_callback: Optional callback for progress updates
            
        Returns:
            List of paths to generated video files
        """
        
        output_dir.mkdir(parents=True, exist_ok=True)
        generated_paths = []
        
        # Collect character anchor for reference images
        character_ref = anchor_images.get("character") if anchor_images else None
        setting_ref = anchor_images.get("setting") if anchor_images else None
        
        for i, scene_prompt in enumerate(video_script.scene_prompts):
            scene_num = scene_prompt.scene_number
            output_path = output_dir / f"scene_{scene_num}.mp4"
            
            # Get scene-specific anchor or use as first frame
            scene_anchor = anchor_images.get(f"scene_{scene_num}") if anchor_images else None
            
            # Collect reference images for consistency
            ref_images = []
            if character_ref and Path(character_ref).exists():
                ref_images.append(character_ref)
            
            if progress_callback:
                progress_callback(f"Starting Scene {scene_num} of {len(video_script.scene_prompts)}")
            
            try:
                path = await self.generate_video(
                    scene_prompt=scene_prompt,
                    output_path=output_path,
                    reference_image_path=scene_anchor,  # Use scene anchor as first frame
                    reference_images=ref_images if ref_images else None,
                    progress_callback=progress_callback
                )
                generated_paths.append(path)
                
            except Exception as e:
                if progress_callback:
                    progress_callback(f"Failed to generate Scene {scene_num}: {str(e)}")
                # Continue with other scenes even if one fails
                continue
        
        return generated_paths
