"""Question Parser Agent - Extracts structured information from math problems."""
from typing import Optional
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
import base64
from pathlib import Path

from src.config import settings


class MathEntity(BaseModel):
    """An entity (person, object) in the math problem."""
    name: str = Field(description="Name of the entity (e.g., 'Tiya', 'shopkeeper')")
    role: str = Field(description="Role in the problem (e.g., 'main character', 'friend', 'seller')")
    initial_value: Optional[float] = Field(default=None, description="Initial quantity/amount associated")
    unit: Optional[str] = Field(default=None, description="Unit of the value (e.g., 'rupees', 'apples')")


class MathOperation(BaseModel):
    """A mathematical operation to be performed."""
    operation: str = Field(description="Type: 'addition', 'subtraction', 'multiplication', 'division'")
    operand1: float = Field(description="First operand")
    operand2: float = Field(description="Second operand")
    result: float = Field(description="Result of the operation")
    context: str = Field(description="What this operation represents in the story")
    step_order: int = Field(description="Order of this step in the solution")


class ParsedQuestion(BaseModel):
    """Structured representation of a parsed math problem."""
    original_question: str = Field(description="The original question text")
    story_summary: str = Field(description="Brief summary of the story/scenario")
    entities: list[MathEntity] = Field(description="Characters and objects in the problem")
    operations: list[MathOperation] = Field(description="Math operations in order")
    final_question: str = Field(description="What is being asked")
    final_answer: float = Field(description="The numerical answer")
    answer_unit: str = Field(description="Unit of the answer")
    difficulty_level: str = Field(description="'easy', 'medium', or 'hard'")
    suggested_character_type: str = Field(description="Suggested cartoon character type: 'human', 'animal', 'fantasy'")


QUESTION_PARSER_PROMPT = """You are an expert at understanding math word problems for primary school children (ages 6-10).

Analyze the following math problem and extract all the key information needed to create an animated educational video.

**Your task:**
1. Identify all characters/entities and their initial values
2. Break down ALL mathematical operations step by step in order
3. Determine the final answer
4. Suggest appropriate cartoon character types that would appeal to children

**Guidelines:**
- Be thorough - identify every number and what it represents
- Order operations in the sequence they should be solved
- Make the story summary child-friendly and engaging
- For character types, consider:
  * 'human' - for relatable everyday scenarios
  * 'animal' - for fun, whimsical problems
  * 'fantasy' - for magical or creative scenarios

**Math Problem:**
{question}

Respond with a structured JSON matching the ParsedQuestion schema."""


class QuestionParserAgent:
    """Agent that parses math problems from text or images."""
    
    def __init__(self):
        self.llm = ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.google_api_key,
            temperature=0.1
        )
    
    def _encode_image(self, image_path: str) -> str:
        """Encode image to base64."""
        with open(image_path, "rb") as f:
            return base64.standard_b64encode(f.read()).decode("utf-8")
    
    def _get_image_mime_type(self, image_path: str) -> str:
        """Get MIME type based on file extension."""
        ext = Path(image_path).suffix.lower()
        mime_types = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".gif": "image/gif",
            ".webp": "image/webp"
        }
        return mime_types.get(ext, "image/jpeg")
    
    async def parse_from_text(self, question: str) -> ParsedQuestion:
        """Parse a math problem from text."""
        prompt = QUESTION_PARSER_PROMPT.format(question=question)
        
        response = await self.llm.with_structured_output(ParsedQuestion).ainvoke(prompt)
        return response
    
    async def parse_from_image(self, image_path: str) -> ParsedQuestion:
        """Parse a math problem from an image."""
        image_data = self._encode_image(image_path)
        mime_type = self._get_image_mime_type(image_path)
        
        message = HumanMessage(
            content=[
                {
                    "type": "text",
                    "text": """First, read and transcribe the math problem shown in this image.
Then analyze it following these instructions:

""" + QUESTION_PARSER_PROMPT.format(question="[Transcribe from image above]")
                },
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime_type};base64,{image_data}"}
                }
            ]
        )
        
        response = await self.llm.with_structured_output(ParsedQuestion).ainvoke([message])
        return response
    
    async def parse(self, question: Optional[str] = None, image_path: Optional[str] = None) -> ParsedQuestion:
        """Parse a math problem from either text or image."""
        if question:
            return await self.parse_from_text(question)
        elif image_path:
            return await self.parse_from_image(image_path)
        else:
            raise ValueError("Either question text or image_path must be provided")
