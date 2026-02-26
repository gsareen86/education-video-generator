# Math Video Generator - Educational Math Visualization

An AI-powered application that transforms language-based math problems into engaging animated explanation videos for children.

## Features

- 📷 **Image or Text Input**: Upload a photo of a math problem or type it in
- 🤖 **Multi-Agent AI System**: Uses LangGraph with specialized agents for parsing, planning, and scripting
- 🎬 **Video Generation**: Creates animated explanations using Google's Veo 3 AI
- 🎵 **Synced Audio**: Narration and sound effects synchronized with visuals
- 👧 **Child-Friendly**: Cartoon-style animations with fun, engaging storytelling

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Set Up Environment

Copy `.env.example` to `.env` and add your API key:

```bash
cp .env.example .env
```

Edit `.env`:
```
GOOGLE_API_KEY=your_gemini_api_key_here
```

### 3. Run the Application

```bash
python -m uvicorn main:app --reload --port 8000
```

Open http://localhost:8000 in your browser.

## Project Structure

```
fusion-planck/
├── main.py                     # FastAPI application entry point
├── requirements.txt            # Python dependencies
├── .env.example               # Environment template
├── static/                    # Frontend assets
│   ├── css/style.css
│   └── js/app.js
├── templates/                 # HTML templates
│   └── index.html
├── src/
│   ├── agents/               # LangGraph specialized agents
│   │   ├── question_parser.py
│   │   ├── story_planner.py
│   │   ├── visual_script_writer.py
│   │   └── supervisor.py
│   ├── graph/
│   │   └── workflow.py       # LangGraph workflow
│   ├── video/
│   │   ├── anchor_generator.py
│   │   ├── veo_generator.py
│   │   └── video_processor.py
│   └── config.py
└── output/                   # Generated videos
```

## How It Works

1. **Question Parser Agent**: Extracts characters, numbers, and operations from the math problem
2. **Story Planner Agent**: Creates a 3-4 scene story with coherent flow and anchor points
3. **Visual Script Writer Agent**: Generates detailed Veo 3 prompts with cartoon visuals and fun narration
4. **Anchor Image Generator**: Creates reference images for visual consistency across clips
5. **Veo 3 Video Generator**: Produces 8-second clips with synchronized audio
6. **Video Processor**: Stitches clips into a seamless final video

## API Requirements

- **Google AI API Key** with access to:
  - Gemini 2.0 (for agents)
  - Veo 3 (for video generation)
  - Imagen 3 (for anchor images)

## License

MIT
