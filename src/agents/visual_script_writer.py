"""Visual Script Writer Agent - Generates detailed Veo 3.1 prompts for each scene.

Based on official Veo Prompt Guide: https://ai.google.dev/gemini-api/docs/video#prompt-guide

Prompt Elements (from official docs):
- Subject: The object, person, animal, or scenery
- Action: What the subject is doing (walking, running, etc.)
- Style: Film style keywords (cartoon, animated, etc.)
- Camera: aerial view, eye-level, dolly shot, etc. [Optional]
- Composition: wide shot, close-up, two-shot [Optional]
- Focus: shallow focus, macro lens, etc. [Optional]
- Ambiance: Color and light (warm tones, bright, etc.) [Optional]

Audio Prompting (from official docs):
- Dialogue: Use quotes for speech (e.g., "Hello!" she says cheerfully)
- Sound Effects: Explicitly describe sounds (coins clinking, doors opening)
- Ambient Noise: Describe environment soundscape (cheerful music playing)
"""
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI

from src.config import settings
from src.agents.story_planner import StoryPlan, Scene


class VeoScenePrompt(BaseModel):
    """A complete Veo 3.1 prompt for generating one scene."""
    scene_number: int = Field(description="Scene number")
    
    # Main prompt - optimized for Veo 3.1
    video_prompt: str = Field(description="The complete Veo 3.1 prompt for video generation")
    
    # Negative prompt - describes what NOT to include (no instructive language)
    negative_prompt: str = Field(description="Elements to avoid (describe, don't use 'no' or 'don't')")
    
    # Generation settings
    duration_seconds: int = Field(description="Duration: 4, 6, or 8 seconds")
    
    # Reference image prompt (for anchor image generation)
    anchor_image_prompt: str = Field(description="Prompt for generating the anchor/reference image")


class VideoScript(BaseModel):
    """Complete video script with all scene prompts."""
    title: str = Field(description="Video title")
    total_scenes: int = Field(description="Number of scenes")
    scene_prompts: list[VeoScenePrompt] = Field(description="Veo prompts for each scene")
    
    # Anchor image prompts for consistency
    character_anchor_prompt: str = Field(description="Prompt for main character reference image")
    setting_anchor_prompt: str = Field(description="Prompt for setting reference image")


# Official Veo 3.1 Prompt Template based on documentation
VEO_PROMPT_TEMPLATE = """You are an expert at writing prompts for Google's Veo 3.1 AI video generator.

**OFFICIAL VEO 3.1 PROMPT STRUCTURE (from Google's documentation):**

1. **Subject**: The main character/object (e.g., "A cheerful cartoon girl with brown hair")
2. **Action**: What they're doing (e.g., "hands over money", "walks to the shop")
3. **Style**: Animation style (e.g., "colorful cartoon animation", "2D animated style")
4. **Camera**: Shot type (e.g., "medium shot", "close-up", "wide shot")
5. **Composition**: How the scene is framed (e.g., "two-shot showing both characters")
6. **Ambiance**: Lighting and mood (e.g., "bright cheerful lighting", "warm sunny tones")

**AUDIO PROMPTING (CRITICAL - from official docs):**
- **Dialogue**: Put speech in QUOTES with speaker action
  Example: "Here's 100 rupees for you!" she says with a warm smile.
- **Sound Effects**: Describe sounds explicitly
  Example: Coins clink as they change hands. A cash register beeps.
- **Ambient/Music**: Describe background audio
  Example: Cheerful upbeat music plays in the background.

**IMPORTANT RULES:**
- Use descriptive adjectives (vibrant, cheerful, gentle, excited)
- Include facial expressions for emotions
- Keep prompts 100-200 words for best results
- For math: describe text/numbers appearing on screen as graphics

**STORY CONTEXT:**
{story_plan}

**SCENE TO CONVERT:**
Scene {scene_number}: {scene_title}

Visual Description: {visual_description}
Character Actions: {character_actions}
Math to Display: {math_shown}
Narration Text: {narration_script}
Character Dialogue: {character_dialogue}
Sound Effects Needed: {sound_effects}

**CHARACTER ANCHOR (for visual consistency):**
{main_character}

**SETTING:**
{setting}

**COLOR PALETTE:**
{color_palette}

**YOUR TASK:**
Write a single, cohesive Veo 3.1 prompt (100-200 words) that:
1. Uses the cartoon animation style throughout
2. Includes the narration as voice-over (narrator speaks: "...")
3. Shows the math equation as animated text on screen
4. Uses proper dialogue format with quotes
5. Describes sound effects explicitly
6. Maintains the cheerful, educational, child-friendly tone

Write ONLY the prompt, nothing else."""


# Negative prompt following official guidelines (describe what to avoid, don't use "no" or "don't")
NEGATIVE_PROMPT_TEMPLATE = """realistic humans, photorealistic style, scary imagery, horror elements, 
violence, dark themes, complex cluttered backgrounds, adult content, 
illegible small text, rapid camera shaking, blurry frames, low quality rendering, 
distorted facial features, inconsistent character appearance, wall, frame, borders"""


class VisualScriptWriterAgent:
    """Agent that generates optimized Veo 3.1 prompts following official guidelines."""
    
    def __init__(self):
        self.llm = ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.google_api_key,
            temperature=0.7  # Slightly higher for creative prompts
        )
    
    def _get_duration(self, hint: str) -> int:
        """Convert duration hint to seconds (Veo 3.1 supports 4, 5, 6, or 8 seconds)."""
        durations = {
            "short": 4,
            "medium": 6,
            "full": 8
        }
        return durations.get(hint.lower(), 8)
    
    def _build_direct_prompt(self, scene: Scene, story_plan: StoryPlan) -> str:
        """Build a Veo 3.1 prompt directly following official format.
        
        This creates a fallback prompt in case the LLM generation fails.
        """
        # Build the prompt following official structure
        parts = []
        
        # Style and Subject
        parts.append(f"Colorful 2D cartoon animation, {story_plan.cartoon_style} style.")
        
        # Main character and setting
        parts.append(f"{story_plan.anchor.main_character_description}.")
        
        # Scene description with action
        parts.append(f"{scene.visual_description}. {scene.character_actions}.")
        
        # Camera and composition
        parts.append("Medium shot, eye-level perspective.")
        
        # Math display
        if scene.math_shown:
            parts.append(f"Animated text appears on screen showing: {scene.math_shown}.")
        
        # Narration as voice-over
        if scene.narration_script:
            parts.append(f'A friendly narrator voice says: "{scene.narration_script}"')
        
        # Character dialogue with quotes
        if scene.character_dialogue:
            parts.append(f'{scene.character_dialogue}')
        
        # Sound effects
        if scene.sound_effects:
            sfx = ", ".join(scene.sound_effects)
            parts.append(f"Sound effects: {sfx}.")
        
        # Ambiance
        parts.append(f"{story_plan.anchor.color_palette}, cheerful bright atmosphere.")
        
        return " ".join(parts)
    
    async def _create_scene_prompt(self, scene: Scene, story_plan: StoryPlan) -> VeoScenePrompt:
        """Create a Veo 3.1 prompt for a single scene following official guidelines."""
        
        prompt = VEO_PROMPT_TEMPLATE.format(
            story_plan=f"{story_plan.story_title} - {story_plan.cartoon_style} style for children ages 6-10",
            scene_number=scene.scene_number,
            scene_title=scene.title,
            visual_description=scene.visual_description,
            character_actions=scene.character_actions,
            math_shown=scene.math_shown or "None",
            narration_script=scene.narration_script,
            character_dialogue=scene.character_dialogue or "None",
            sound_effects=", ".join(scene.sound_effects) if scene.sound_effects else "None",
            main_character=story_plan.anchor.main_character_description,
            setting=story_plan.anchor.setting_description,
            color_palette=story_plan.anchor.color_palette
        )
        
        try:
            # Generate the optimized Veo prompt using LLM
            response = await self.llm.ainvoke(prompt)
            veo_prompt = response.content.strip()
            
            # Clean up any markdown or extra formatting
            if veo_prompt.startswith("```"):
                lines = veo_prompt.split("\n")
                veo_prompt = "\n".join(lines[1:-1])
            
            # Ensure it's not too long (1024 token limit for Veo)
            if len(veo_prompt) > 3000:  # Rough character limit
                veo_prompt = veo_prompt[:3000]
                
        except Exception as e:
            # Fallback to direct prompt building
            veo_prompt = self._build_direct_prompt(scene, story_plan)
        
        # Create anchor image prompt for this scene (for reference images)
        anchor_prompt = f"""Colorful cartoon illustration, {story_plan.cartoon_style} style, 
{story_plan.anchor.main_character_description}, {scene.visual_description}, 
{story_plan.anchor.color_palette}, bright vibrant colors, 
child-friendly educational animation style, high quality digital art"""
        
        return VeoScenePrompt(
            scene_number=scene.scene_number,
            video_prompt=veo_prompt,
            negative_prompt=NEGATIVE_PROMPT_TEMPLATE,
            duration_seconds=self._get_duration(scene.duration_hint),
            anchor_image_prompt=anchor_prompt
        )
    
    async def create_video_script(self, story_plan: StoryPlan) -> VideoScript:
        """Create complete video script with all Veo 3.1 prompts."""
        
        scene_prompts = []
        for scene in story_plan.scenes:
            prompt = await self._create_scene_prompt(scene, story_plan)
            scene_prompts.append(prompt)
        
        # Character anchor prompt for reference image (used for visual consistency)
        character_anchor = f"""Single cartoon character illustration, {story_plan.cartoon_style} style,
{story_plan.anchor.main_character_description}, 
standing pose, front view, clear facial features, {story_plan.anchor.color_palette},
simple white background, character design reference sheet, 
high quality digital art, suitable for children's education"""
        
        # Setting anchor prompt for background reference
        setting_anchor = f"""Cartoon background illustration, {story_plan.cartoon_style} style,
{story_plan.anchor.setting_description}, {story_plan.anchor.color_palette},
wide establishing shot, no characters present, environment design,
child-friendly educational setting, high quality digital art"""
        
        return VideoScript(
            title=story_plan.story_title,
            total_scenes=len(scene_prompts),
            scene_prompts=scene_prompts,
            character_anchor_prompt=character_anchor,
            setting_anchor_prompt=setting_anchor
        )
