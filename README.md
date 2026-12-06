# NYT Connections Co-solver

A Python CLI tool that helps solve NYT Connections puzzles using the gpt-6-luna API. The program suggests conceptual groups of 4 words at a time, helping you solve the puzzle step by step.

## Features

- 🎯 **Interactive CLI interface** with command-line word input
- 🤖 **AI-powered suggestions** using gpt-6-luna model
- 🎨 **Colorized output** with emojis and ANSI colors
- 🎯 **Smart final category handling** - automatically detects when only 4 words remain
-  **Debug mode** for troubleshooting API issues

## Requirements

- Python 3.7+
- OpenAI API key
- Internet connection

## Installation

1. **Clone or download the project:**
   ```bash
   git clone <repository-url>
   cd connect4
   ```

2. **Install dependencies with uv:**
   ```bash
   uv sync
   ```

3. **Set up your OpenAI API key:**
   ```bash
   export OPENAI_API_KEY='your-openai-api-key-here'
   ```
   
   Or add it to your shell profile (`.bashrc`, `.zshrc`, etc.):
   ```bash
   echo 'export OPENAI_API_KEY="your-openai-api-key-here"' >> ~/.bashrc
   source ~/.bashrc
   ```

## Usage

### Basic Usage

**Direct word input:**
```bash
python nyt_connections_solver.py word1,word2,word3,...,word16
```

If there is a space in one or more words, put double quotes around the entire word list.

**File input:**
```bash
python nyt_connections_solver.py --file words.txt
```

**With debug mode:**
```bash
python nyt_connections_solver.py word1,word2,word3,...,word16 --debug
```

### Command Line Options

- `words`: Comma-separated list of 16 words
- `--file`: File containing words (one per line or comma-separated)
- `--model`: OpenAI model to use (defaults to `OPENAI_MODEL` env var or `gpt-6-luna`)
- `--debug`: Enable debug output for troubleshooting

### File Format Support

**Comma-separated:**
```
apple,banana,orange,grape,car,truck,bus,bike,red,blue,green,yellow,cat,dog,bird,fish
```

**One per line:**
```
apple
banana
orange
grape
car
truck
bus
bike
red
blue
green
yellow
cat
dog
bird
fish
```

## How It Works

### 1. **Input Processing**
- Accepts 16 words via command line or file
- Auto-detects file format (comma-separated or one-per-line)
- Validates exactly 16 words

### 2. **AI Analysis**
- Uses gpt-6-luna model for high-quality reasoning
- Suggests one group of 4 related words at a time
- Provides category name and explanation for each suggestion

### 3. **Interactive Feedback**
- User responds with color (yellow/green/blue/purple) for correct guesses
- User responds with "no" for wrong guesses
- User responds with "one" for guesses off by one word
- Tracks failed attempts and one-off attempts separately

### 4. **Smart Final Category**
- Automatically detects when only 4 words remain
- Determines the remaining color (the one not used yet)
- Offers option to have AI name the final category
- Considers puzzle solved when final 4 words are identified

### 5. **Error Handling**
- Retry logic with exponential backoff for API failures
- Graceful handling of final category naming errors
- Debug mode for troubleshooting API issues

## Debug Mode

Use `--debug` flag to see detailed API information:
- Full API request payloads
- Response status codes and headers
- Raw API responses
- JSON parsing details
- Retry attempt information

## Troubleshooting

**"OPENAI_API_KEY environment variable not found!"**
- Set your OpenAI API key: `export OPENAI_API_KEY='your-openai-key'`

**"API request failed"**
- Check your internet connection
- Verify your OpenAI API key is valid
- Ensure you have sufficient API credits
- Try running with `--debug` for detailed error information

**"Could not parse API response as JSON"**
- The AI response wasn't properly formatted
- Try running the program again
- Use `--debug` to see the raw API response

**Empty responses from gpt-6-luna**
- The model may need more tokens (already set to 4000)
- Check if the model is available in your region
- Use `--debug` to see detailed API responses
