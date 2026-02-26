"""Video Processor - Stitches multiple clips into a final video.

Compatible with moviepy 2.x which has updated import structure.
"""
from pathlib import Path
from typing import Optional, Callable

# MoviePy 2.x imports
from moviepy import VideoFileClip, concatenate_videoclips, vfx


class VideoProcessor:
    """Processes and stitches video clips into final output."""
    
    def __init__(self):
        self.transition_duration = 0.5  # seconds
    
    def stitch_videos(
        self,
        video_paths: list[Path],
        output_path: Path,
        add_transitions: bool = True,
        progress_callback: Optional[Callable] = None
    ) -> Path:
        """Stitch multiple video clips into one continuous video."""
        
        if not video_paths:
            raise ValueError("No video paths provided")
        
        if progress_callback:
            progress_callback("Loading video clips...")
        
        clips = []
        
        for i, path in enumerate(video_paths):
            if not path.exists():
                if progress_callback:
                    progress_callback(f"Warning: {path} not found, skipping...")
                continue
            
            try:
                clip = VideoFileClip(str(path))
                
                # Add transitions if enabled (using moviepy 2.x method)
                if add_transitions:
                    # Apply crossfade in/out for smoother transitions
                    if i > 0:  # Not first clip - fade in
                        clip = clip.with_effects([vfx.CrossFadeIn(self.transition_duration)])
                    if i < len(video_paths) - 1:  # Not last clip - fade out
                        clip = clip.with_effects([vfx.CrossFadeOut(self.transition_duration)])
                
                clips.append(clip)
                
                if progress_callback:
                    progress_callback(f"Loaded clip {i + 1}/{len(video_paths)}")
                    
            except Exception as e:
                if progress_callback:
                    progress_callback(f"Error loading {path}: {str(e)}")
                continue
        
        if not clips:
            raise ValueError("No valid video clips could be loaded")
        
        if progress_callback:
            progress_callback("Concatenating clips...")
        
        # Concatenate all clips
        final_clip = concatenate_videoclips(clips, method="compose")
        
        if progress_callback:
            progress_callback("Writing final video...")
        
        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Write the final video
        final_clip.write_videofile(
            str(output_path),
            codec='libx264',
            audio_codec='aac',
            fps=24,
            preset='medium',
            threads=4,
            logger=None  # Suppress moviepy progress bar
        )
        
        # Cleanup
        for clip in clips:
            clip.close()
        final_clip.close()
        
        if progress_callback:
            progress_callback(f"Final video saved to {output_path}")
        
        return output_path
    
    def stitch_videos_simple(
        self,
        video_paths: list[Path],
        output_path: Path,
        progress_callback: Optional[Callable] = None
    ) -> Path:
        """Simple video stitching without transitions (for compatibility)."""
        
        if not video_paths:
            raise ValueError("No video paths provided")
        
        if progress_callback:
            progress_callback("Loading video clips...")
        
        clips = []
        
        for i, path in enumerate(video_paths):
            if not path.exists():
                if progress_callback:
                    progress_callback(f"Warning: {path} not found, skipping...")
                continue
            
            try:
                clip = VideoFileClip(str(path))
                clips.append(clip)
                
                if progress_callback:
                    progress_callback(f"Loaded clip {i + 1}/{len(video_paths)}")
                    
            except Exception as e:
                if progress_callback:
                    progress_callback(f"Error loading {path}: {str(e)}")
                continue
        
        if not clips:
            raise ValueError("No valid video clips could be loaded")
        
        if progress_callback:
            progress_callback("Concatenating clips...")
        
        # Simple concatenation without effects
        final_clip = concatenate_videoclips(clips)
        
        if progress_callback:
            progress_callback("Writing final video...")
        
        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Write the final video
        final_clip.write_videofile(
            str(output_path),
            codec='libx264',
            audio_codec='aac',
            fps=24,
            logger=None
        )
        
        # Cleanup
        for clip in clips:
            clip.close()
        final_clip.close()
        
        if progress_callback:
            progress_callback(f"Final video saved to {output_path}")
        
        return output_path
    
    def get_video_duration(self, video_path: Path) -> float:
        """Get duration of a video in seconds."""
        clip = VideoFileClip(str(video_path))
        duration = clip.duration
        clip.close()
        return duration
    
    def get_total_duration(self, video_paths: list[Path]) -> float:
        """Get total duration of all videos combined."""
        total = 0.0
        for path in video_paths:
            if path.exists():
                total += self.get_video_duration(path)
        return total
