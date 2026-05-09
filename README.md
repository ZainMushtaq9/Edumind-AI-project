# Edumind AI Project

This is an AI-powered educational platform built with Flask and various AI agents.

## Features

- User authentication
- Document upload and processing
- AI-powered chat
- Quiz generation
- Study planning
- Document extraction

## Setup

1. Clone the repository:
   ```
   git clone https://github.com/ZainMushtaq9/Edumind-AI-project.git
   cd Edumind-AI-project
   ```

2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

3. Set up environment variables:
   Create a `.env` file in the root directory with:
   ```
   GROQ_API_KEY=your_groq_api_key_here
   SECRET_KEY=your_secret_key_here
   ```

4. Run the application:
   ```
   python app.py
   ```

## Deployment

For deployment, ensure environment variables are set in your hosting platform's environment settings or use GitHub Secrets if deploying via GitHub Actions.

## License

[Add license information here]