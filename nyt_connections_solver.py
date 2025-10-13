#!/usr/bin/env python3
"""
NYT Connections Co-solver
A Python CLI tool that helps solve NYT Connections puzzles using OpenAI API.

This program takes 16 words from a NYT Connections puzzle and uses AI to
suggest conceptual groups of 4 words at a time, helping users solve the puzzle.

Usage:
    python nyt_connections_solver.py word1,word2,word3,...,word16
    python nyt_connections_solver.py --file words.txt
    python nyt_connections_solver.py --file words.txt --debug
"""

import os
import sys
import json
import requests
import argparse
import time
import threading
import re
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass

@dataclass
class GameState:
    """Represents the current state of the Connections game."""
    remaining_words: List[str]
    solved_groups: List[Dict[str, List[str]]]
    failed_attempts: int
    one_off_count: int = 0  # Track one-offs separately for AI feedback
    previous_guesses: List[List[str]] = None  # Track previous guesses to avoid repeats
    one_off_attempts: List[List[str]] = None  # Track one-off attempts with their words
    max_failed_attempts: int = 4
    
    def __post_init__(self):
        if self.previous_guesses is None:
            self.previous_guesses = []
        if self.one_off_attempts is None:
            self.one_off_attempts = []


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="NYT Connections Co-solver",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python nyt_connections_solver.py apple,banana,orange,grape,car,truck,bus,bike,red,blue,green,yellow,cat,dog,bird,fish
  python nyt_connections_solver.py --file words.txt
  python nyt_connections_solver.py --file words.txt --debug
        """
    )
    
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('words', nargs='?', help='Comma-separated list of 16 words')
    group.add_argument('--file', help='File containing words (one per line or comma-separated)')
    
    parser.add_argument('--debug', action='store_true',
                       help='Enable debug output')
    
    return parser.parse_args()


def load_words_from_file(file_path: str) -> List[str]:
    """Load words from file, auto-detecting format."""
    try:
        with open(file_path, 'r') as f:
            content = f.read().strip()
        
        # Try comma-separated first
        if ',' in content:
            words = [word.strip().lower() for word in content.split(',')]
        else:
            # Assume one word per line
            words = [line.strip().lower() for line in content.split('\n') if line.strip()]
        
        if len(words) != 16:
            raise ValueError(f"Expected 16 words, got {len(words)}")
        
        return words
        
    except FileNotFoundError:
        print(f"❌ Error: File '{file_path}' not found")
        sys.exit(1)
    except ValueError as e:
        print(f"❌ Error: {e}")
        sys.exit(1)


def load_words_from_args(words_arg: str) -> List[str]:
    """Load words from command line argument."""
    words = [word.strip().lower() for word in words_arg.split(',')]
    
    if len(words) != 16:
        print(f"❌ Error: Expected 16 words, got {len(words)}")
        sys.exit(1)
    
    return words


class NYTConnectionsSolver:
    """Main class for the NYT Connections co-solver."""
    
    def __init__(self, debug_mode: bool = False):
        self.api_key = os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            print("❌ Error: OPENAI_API_KEY environment variable not found!")
            print("Please set your OpenAI API key:")
            print("export OPENAI_API_KEY='your-api-key-here'")
            sys.exit(1)
        
        self.base_url = "https://api.openai.com/v1/chat/completions"
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        self.debug_mode = debug_mode
        self.total_thinking_time = 0.0  # Track total thinking time
        self.animation_running = False  # Control animation thread
        
        # ANSI color codes for better output
        self.colors = {
            'red': '\033[91m',
            'green': '\033[92m',
            'yellow': '\033[93m',
            'bright_yellow': '\033[93;1m',  # Bright yellow
            'blue': '\033[94m',
            'purple': '\033[95m',
            'cyan': '\033[96m',
            'bold': '\033[1m',
            'underline': '\033[4m',
            'end': '\033[0m'
        }
    
    def colorize(self, text: str, color: str) -> str:
        """Add color to text using ANSI escape codes."""
        return f"{self.colors.get(color, '')}{text}{self.colors['end']}"
    
    def create_box(self, content: str, width: int = None) -> str:
        """Create a nicely formatted box around content."""
        # Remove ANSI codes to get actual text width for box calculation
        import re
        clean_content = re.sub(r'\x1b\[[0-9;]*m', '', content)
        
        if width is None:
            width = len(clean_content)
        
        # Ensure width is at least as long as the content
        width = max(width, len(clean_content))
        
        # Create the box
        top_border = "┌" + "─" * (width + 2) + "┐"
        content_line = f"│ {content}{' ' * (width - len(clean_content))} │"
        bottom_border = "└" + "─" * (width + 2) + "┘"
        
        return f"{top_border}\n{content_line}\n{bottom_border}"
    
    def _wrap_text(self, text: str, width: int = 80) -> None:
        """Wrap text to specified width, breaking at word boundaries."""
        words = text.split()
        lines = []
        current_line = []
        current_length = 0
        
        for word in words:
            # Check if adding this word would exceed the width
            if current_length + len(word) + (1 if current_line else 0) > width:
                if current_line:
                    lines.append(' '.join(current_line))
                    current_line = [word]
                    current_length = len(word)
                else:
                    # Single word longer than width, add it anyway
                    lines.append(word)
                    current_length = 0
            else:
                current_line.append(word)
                current_length += len(word) + (1 if current_line else 0)
        
        # Add the last line if it has content
        if current_line:
            lines.append(' '.join(current_line))
        
        # Print each line with proper indentation
        for line in lines:
            print(f"   {line}")
    
    def display_current_game_state(self, game_state: GameState, attempt_number: int) -> None:
        """Display the current game state in a visually appealing way."""
        print("\n" + "═" * 80)
        print(f"\n{self.colorize('🎮', 'bold')} {self.colorize(f'Round {attempt_number}', 'underline')}")
        
        # Display found categories grouped by color
        if game_state.solved_groups:
            print(f"\n{self.colorize('✅ Found Categories:', 'bold')}")
            
            # Color mapping for display
            color_info = {
                'yellow': {'emoji': '🟡', 'name': 'Yellow', 'color_code': 'yellow'},
                'green': {'emoji': '🟢', 'name': 'Green', 'color_code': 'green'},
                'blue': {'emoji': '🔵', 'name': 'Blue', 'color_code': 'blue'},
                'purple': {'emoji': '🟣', 'name': 'Purple', 'color_code': 'purple'}
            }
            
            # Display categories in the order they were found
            for i, group in enumerate(game_state.solved_groups, 1):
                stored_color = group.get('color', '').lower()
                if stored_color in color_info:
                    color_data = color_info[stored_color]
                    words_text = ', '.join(group['words'])
                    category_name = f"{color_data['name']} Category:"
                    print(f"{color_data['emoji']} {self.colorize(category_name, color_data['color_code'])} {self.colorize(words_text, color_data['color_code'])}")
                else:
                    # Fallback for groups without stored color
                    words_text = ', '.join(group['words'])
                    print(f"⚪ {self.colorize(f'Group {i}:', 'cyan')} {words_text}")
        
        # Display remaining words with better formatting
        if game_state.remaining_words:
            print(f"\n{self.colorize('🔍 Remaining Words:', 'underline')} {self.colorize(f'({len(game_state.remaining_words)} left)', 'cyan')}")
            
            # Display words in a more organized grid-like format
            words_per_line = 4
            for i in range(0, len(game_state.remaining_words), words_per_line):
                line_words = game_state.remaining_words[i:i + words_per_line]
                # Pad shorter lines to maintain alignment
                while len(line_words) < words_per_line:
                    line_words.append("")
                
                # Format each word with consistent spacing
                formatted_words = []
                for word in line_words:
                    if word:  # Only format non-empty words
                        formatted_words.append(f"{self.colorize('•', 'cyan')} {self.colorize(word, 'bold')}")
                    else:
                        formatted_words.append("")
                
                # Join with consistent spacing
                print("  " + "  ".join(f"{word:<20}" for word in formatted_words))
        else:
            print(f"\n{self.colorize('🎉 All words categorized!', 'green')}")
    
    def show_thinking_progress(self):
        """Show thinking progress indicator with animated dots."""
        print(f"\n{self.colorize('🤔', 'yellow')} {self.colorize('Thinking', 'bold')}", end="", flush=True)
    
    def animate_thinking_dots(self, duration: float):
        """Show animated dots while thinking."""
        # Use a shared variable to control the animation
        self.animation_running = True
        
        def animate():
            dots = [".", "..", "...", "...."]
            start_time = time.time()
            i = 0
            while self.animation_running and time.time() - start_time < duration:
                # Clear the line and show progressive dots with padding to clear any leftover characters
                current_dots = dots[i % len(dots)]
                padding = " " * (4 - len(current_dots))  # Pad to clear any leftover dots
                print(f"\r{self.colorize('🤔', 'yellow')} {self.colorize('Thinking', 'bold')}{current_dots}{padding}", end="", flush=True)
                time.sleep(0.5)
                i += 1
        
        # Start animation in a separate thread
        animation_thread = threading.Thread(target=animate)
        animation_thread.daemon = True
        animation_thread.start()
        return animation_thread
    
    def create_prompt(self, game_state: GameState) -> str:
        """Create the prompt for the OpenAI API based on current game state."""
        remaining_words_str = ", ".join(game_state.remaining_words)
        
        failed_attempts_note = ""
        if game_state.failed_attempts > 0:
            failed_attempts_note = f"\n\nNote: {game_state.failed_attempts} previous suggestions were not accepted. Please try a different grouping."
        
        # Add note about one-off attempts if any (tracked separately for AI feedback)
        one_off_note = ""
        if game_state.one_off_count > 0:
            one_off_note = f"\n\nNote: {game_state.one_off_count} previous suggestions were close but off by one word. Be more careful with word selection."
            # Include the specific one-off attempts so AI knows which 3 words belong together
            one_off_details = "\n\nOne-off attempts (3 of these 4 words belong together):"
            for attempt in game_state.one_off_attempts:
                one_off_details += f"\n- {', '.join(attempt)}"
            one_off_note += one_off_details
        
        # Add list of previous guesses to avoid repeats
        previous_guesses_note = ""
        if game_state.previous_guesses:
            previous_guesses_note = "\n\nPrevious guesses (do not repeat these exact combinations):"
            for guess in game_state.previous_guesses:
                previous_guesses_note += f"\n- {', '.join(guess)}"
        

        
        prompt = f"""You are helping solve a NYT Connections puzzle. You need to find groups of 4 words that share a common theme or category.

Remaining words: {remaining_words_str}{failed_attempts_note}{one_off_note}{previous_guesses_note}

Instructions:
1. Look at the remaining words and identify ONE group of 4 words that share a clear, specific theme or category
2. Return ONLY a JSON object with this structure:
{{
    "group": ["word1", "word2", "word3", "word4"],
    "category": "brief category name",
    "explanation": "clear explanation of why these words belong together"
}}

Important:
- Only suggest ONE group at a time
- The category should be specific and clear (e.g., "Types of Trees", "Famous Scientists", "Sports Equipment")
- Make sure all 4 words clearly fit the category
- If you're unsure about a grouping, don't suggest it
- Focus on the most obvious and clear connection
- If previous attempts were off by one word, be extra careful with word selection
- Do not repeat any previous guesses exactly

Return only the JSON object, no other text."""
        
        return prompt
    
    def call_openai_api(self, prompt: str) -> Optional[Dict]:
        """Make a call to the OpenAI API and return the response."""
        payload = {
            "model": "o4-mini",  # Using o4-mini model as instructed
            "messages": [
                {
                    "role": "system",
                    "content": "You are a helpful assistant that helps solve NYT Connections puzzles by identifying groups of 4 words that share a common theme or category."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "max_completion_tokens": 4000,  # Increased for reliability across full game (up to 8 rounds)
            "response_format": {"type": "json_object"}
            # Note: o4-mini only supports default temperature (1), no custom temperature allowed
        }
        
        # TEMPORARY: Print the prompt
        # print(f"🔍 Debug: Prompt: {prompt}")

        if self.debug_mode:
            print(f"🔍 Debug: Full payload: {json.dumps(payload, indent=2)}")
        
        try:
            if self.debug_mode:
                print(f"🔍 Debug: Making API request to {self.base_url}")
                print(f"🔍 Debug: Model: {payload['model']}")
                print(f"🔍 Debug: Payload keys: {list(payload.keys())}")
            
            # Show thinking progress and start timer
            start_time = time.time()
            self.show_thinking_progress()
            
            # Start animated dots
            animation_thread = self.animate_thinking_dots(120)  # Max 120 seconds timeout
            
            response = requests.post(
                self.base_url,
                headers=self.headers,
                json=payload,
                timeout=120
            )
            
            # Stop the animation
            self.animation_running = False
            
            # Calculate thinking time and update progress
            thinking_time = time.time() - start_time
            self.total_thinking_time += thinking_time  # Add to total
            
            # Clear the animated line and show final result
            print(f"\r{self.colorize('🤔', 'yellow')} {self.colorize('Thinking', 'bold')} (thought for {thinking_time:.1f} seconds)    ")
            
            if response.status_code != 200:
                if self.debug_mode:
                    print(f"🔍 Debug: Response status: {response.status_code}")
                    print(f"🔍 Debug: Response headers: {dict(response.headers)}")
                    print(f"🔍 Debug: Response body: {response.text}")
                print(f"❌ API request failed: {response.status_code}")
                print(f"Response: {response.text}")
                response.raise_for_status()
            
            if self.debug_mode:
                print(f"🔍 Debug: Response status: {response.status_code}")
                print(f"🔍 Debug: Full response: {response.text}")
            
            result = response.json()
            
            if self.debug_mode:
                print(f"🔍 Debug: Full result structure: {json.dumps(result, indent=2)}")
            
            content = result['choices'][0]['message']['content'].strip()
            
            if self.debug_mode:
                print(f"🔍 Debug: Raw API response content: {content}")
                print(f"🔍 Debug: Content length: {len(content)}")
                print(f"🔍 Debug: Content is empty: {not content.strip()}")
            

            
            # Try to parse JSON from the response
            try:
                # Remove any markdown formatting if present
                if content.startswith("```json"):
                    content = content[7:]
                if content.endswith("```"):
                    content = content[:-3]
                
                parsed_response = json.loads(content.strip())
                if self.debug_mode:
                    print(f"🔍 Debug: Successfully parsed JSON: {parsed_response}")
                return parsed_response
                
            except json.JSONDecodeError as e:
                print("❌ Error: Could not parse API response as JSON")
                print(f"JSON Error: {e}")
                print(f"Raw response: {content}")
                return None
                
        except requests.exceptions.RequestException as e:
            # Stop the animation
            self.animation_running = False
            print(f"\r❌ API request failed: {e}    ")
            return None
        except Exception as e:
            # Stop the animation
            self.animation_running = False
            print(f"\r❌ Unexpected error: {e}    ")
            return None
    
    def display_suggestion(self, suggestion: Dict, attempt_number: int) -> None:
        """Display the AI suggestion to the user."""
        print(f"\n{self.colorize('🤖', 'bold')} {self.colorize(f'AI Suggestion #{attempt_number}', 'bold')}")
        
        # Create colorized versions
        group_colored = f"{self.colorize('🎯 Group:', 'cyan')} {self.colorize(', '.join(suggestion['group']), 'cyan')}"
        category_colored = f"{self.colorize('📝 Category:', 'yellow')} {self.colorize(suggestion['category'], 'yellow')}"
        
        # Create multi-line box content
        box_content = f"{group_colored}\n{category_colored}"
        
        # Find the longest line to determine box width
        lines = box_content.split('\n')
        max_width = max(len(re.sub(r'\x1b\[[0-9;]*m', '', line)) for line in lines)
        
        # Create the box
        print("┌" + "─" * (max_width + 2) + "┐")
        for line in lines:
            clean_line = re.sub(r'\x1b\[[0-9;]*m', '', line)
            print(f"│ {line}{' ' * (max_width - len(clean_line))} │")
        print("└" + "─" * (max_width + 2) + "┘")
        
        # Display explanation with better formatting
        print(f"\n{self.colorize('💡', 'green')} {self.colorize('Explanation:', 'bold')}")
        self._wrap_text(suggestion['explanation'], width=80)
    
    def get_user_feedback(self) -> Tuple[bool, Optional[str], bool]:
        """Get user feedback on the suggestion."""
        while True:
            print(f"\n{self.colorize('❓', 'bold')} {self.colorize('How did this group work?', 'bold')}")
            print()
            
            # Create a more visually appealing options display
            print(f"  {self.colorize('✅ CORRECT:', 'green')}")
            print(f"    {self.colorize('🟡', 'yellow')} [Y]ellow  {self.colorize('🟢', 'green')} [G]reen  {self.colorize('🔵', 'blue')} [B]lue  {self.colorize('🟣', 'purple')} [P]urple")
            print(f"    {self.colorize('(color indicates difficulty)', 'cyan')}")
            print()
            print(f"  {self.colorize('❌ INCORRECT:', 'red')}")
            print(f"    {self.colorize('❌', 'red')} [N]o = {self.colorize('completely wrong', 'red')}")
            print(f"    {self.colorize('⚠️', 'yellow')} [1]/[O]ne = {self.colorize('wrong but only off by one word', 'yellow')}")
            print()
            
            response = input(f"{self.colorize('Response:', 'bold')} ").strip().lower()
            
            if response in ['yellow', 'green', 'blue', 'purple', 'y', 'g', 'b', 'p']:
                # Map shortcuts to full color names
                color_map = {'y': 'yellow', 'g': 'green', 'b': 'blue', 'p': 'purple'}
                color = color_map.get(response, response)
                return True, color.capitalize(), False
            elif response in ['no', 'n']:
                return False, None, False
            elif response in ['one', '1', 'o']:
                return False, None, True  # One-off attempt
            else:
                print(f"\n{self.colorize('❌', 'red')} Please enter: [Y]ellow, [G]reen, [B]lue, [P]urple, [N]o, [1]/[O]ne")
    
    def update_game_state(self, game_state: GameState, suggestion: Dict, 
                         accepted: bool, category: Optional[str] = None, was_one_off: bool = False) -> None:
        """Update the game state based on user feedback."""
        if accepted:
            # Add to solved groups with proper field separation
            group_data = {
                'words': suggestion['group'],
                'category': suggestion['category'],  # Keep AI-derived category
                'explanation': suggestion['explanation'],  # Keep AI-derived explanation
                'color': category.lower() if category else None  # Store user-provided color separately
            }
            game_state.solved_groups.append(group_data)
            
            # Remove words from remaining list
            for word in suggestion['group']:
                if word in game_state.remaining_words:
                    game_state.remaining_words.remove(word)
            
            print(f"\n{self.colorize('✅', 'green')} {self.colorize('Group accepted!', 'green')} {self.colorize(f'{len(game_state.remaining_words)} words remaining', 'cyan')}")
        else:
            # Track the failed attempt
            game_state.failed_attempts += 1
            game_state.previous_guesses.append(suggestion['group'])
            
            if was_one_off:
                game_state.one_off_count += 1  # Track for AI feedback
                game_state.one_off_attempts.append(suggestion['group'])  # Track the words
                print(f"\n{self.colorize('⚠️', 'yellow')} {self.colorize('Group was close but off by one word!', 'yellow')} {self.colorize(f'Failed attempts: {game_state.failed_attempts}/{game_state.max_failed_attempts}', 'red')}")
            else:
                print(f"\n{self.colorize('❌', 'red')} {self.colorize('Group rejected.', 'red')} {self.colorize(f'Failed attempts: {game_state.failed_attempts}/{game_state.max_failed_attempts}', 'red')}")
    
    def display_final_results(self, game_state: GameState) -> None:
        """Display the final results of the game."""
        print(f"\n{self.colorize('🎉', 'bold')} {self.colorize('Game Complete!', 'bold')}")
        print("═" * 60)
        
        if game_state.solved_groups:
            print(f"\n{self.colorize('🏆', 'bold')} {self.colorize('SOLVED GROUPS:', 'bold')}")
            print()
            
            for i, group in enumerate(game_state.solved_groups, 1):
                # Use stored color or determine from category name
                stored_color = group.get('color')
                if stored_color:
                    # Use stored color
                    if stored_color == 'yellow':
                        color_emoji = "🟡"
                        color_name = "Yellow"
                    elif stored_color == 'green':
                        color_emoji = "🟢"
                        color_name = "Green"
                    elif stored_color == 'blue':
                        color_emoji = "🔵"
                        color_name = "Blue"
                    elif stored_color == 'purple':
                        color_emoji = "🟣"
                        color_name = "Purple"
                    else:
                        color_emoji = "⚪"  # fallback
                        color_name = "Unknown"
                else:
                    # Fallback to parsing category name (for backward compatibility)
                    category_lower = group['category'].lower()
                    if "yellow" in category_lower:
                        color_emoji = "🟡"
                        color_name = "Yellow"
                    elif "green" in category_lower:
                        color_emoji = "🟢"
                        color_name = "Green"
                    elif "blue" in category_lower:
                        color_emoji = "🔵"
                        color_name = "Blue"
                    elif "purple" in category_lower:
                        color_emoji = "🟣"
                        color_name = "Purple"
                    else:
                        color_emoji = "⚪"  # fallback
                        color_name = "Unknown"
                
                # Create a nice box for each group
                words_text = ', '.join(group['words'])
                group_header = f"{color_emoji} {color_name} Group: {words_text}"
                
                # Create colorized content
                category_line = f"{self.colorize('Category:', 'cyan')} {group['category']}"
                explanation_line = f"{self.colorize('Explanation:', 'yellow')} {group['explanation']}"
                
                # Create multi-line box content
                box_content = f"{self.colorize(group_header, 'bold')}\n{category_line}\n{explanation_line}"
                
                # Find the longest line to determine box width
                lines = box_content.split('\n')
                max_width = max(len(re.sub(r'\x1b\[[0-9;]*m', '', line)) for line in lines)
                max_width = min(max_width, 80)  # Cap at reasonable width
                
                # Create the box with separator
                print("┌" + "─" * (max_width + 2) + "┐")
                for i, line in enumerate(lines):
                    clean_line = re.sub(r'\x1b\[[0-9;]*m', '', line)
                    print(f"│ {line}{' ' * (max_width - len(clean_line))} │")
                    if i == 0:  # Add separator after first line
                        print("├" + "─" * (max_width + 2) + "┤")
                print("└" + "─" * (max_width + 2) + "┘")
                print()
        
        if game_state.remaining_words:
            print(f"\n{self.colorize('❌', 'red')} {self.colorize('Unsolved words:', 'bold')} {self.colorize(', '.join(game_state.remaining_words), 'bold')}")
            print()
        
        # Enhanced stats section
        print(f"{self.colorize('📊', 'bold')} {self.colorize('STATS:', 'bold')}")
        
        # Create stats content
        stats_lines = [
            f"{self.colorize('Total groups solved:', 'green')} {len(game_state.solved_groups):>2}",
            f"{self.colorize('Failed attempts:', 'red')} {game_state.failed_attempts:>2}",
            f"{self.colorize('Thinking time:', 'cyan')} {self.total_thinking_time:>5.1f}s"
        ]
        
        # Find the longest line for consistent box width
        max_width = max(len(re.sub(r'\x1b\[[0-9;]*m', '', line)) for line in stats_lines)
        
        # Create the stats box
        print("┌" + "─" * (max_width + 2) + "┐")
        for line in stats_lines:
            clean_line = re.sub(r'\x1b\[[0-9;]*m', '', line)
            print(f"│ {line}{' ' * (max_width - len(clean_line))} │")
        print("└" + "─" * (max_width + 2) + "┘")
        
        if game_state.failed_attempts >= game_state.max_failed_attempts:
            print(f"\n{self.colorize('⚠️', 'yellow')} {self.colorize('Maximum failed attempts reached!', 'yellow')}")
        elif len(game_state.solved_groups) == 4:
            print(f"\n{self.colorize('🎯', 'green')} {self.colorize('Perfect solve! All groups found!', 'green')}")
    
    def run(self, words: List[str]):
        """Main game loop."""
        print(f"\n{self.colorize('🎯', 'bold')} {self.colorize('NYT Connections Co-solver', 'bold')}")
        print("═" * 60)
        
        # Initialize game state
        game_state = GameState(
            remaining_words=words.copy(),
            solved_groups=[],
            failed_attempts=0
        )
        
        start_text = "Let's start solving!"
        print(f"\n{self.colorize('✅', 'green')} {self.colorize('Got', 'green')} {self.colorize(f'{len(words)} words', 'cyan')}. {self.colorize(start_text, 'bold')}")
        
        attempt_number = 1
        
        # Main game loop
        while (len(game_state.remaining_words) >= 4 and 
               game_state.failed_attempts < game_state.max_failed_attempts):
            
            # Display current game state in a visually appealing way
            self.display_current_game_state(game_state, attempt_number)
            
            # Check if we have exactly 4 words left (final category)
            if len(game_state.remaining_words) == 4:
                print(f"\n{self.colorize('🎯', 'bold')} {self.colorize('Final Category!', 'bold')}")
                print(f"{self.colorize('🔍', 'cyan')} {self.colorize('Last 4 Words:', 'bold')} {self.colorize(', '.join(game_state.remaining_words), 'bold')}")
                
                # Determine the color based on solved groups
                colors_used = [group.get('color', '').lower() for group in game_state.solved_groups if group.get('color')]
                available_colors = ['yellow', 'green', 'blue', 'purple']
                remaining_color = None
                
                for color in available_colors:
                    if color not in colors_used:
                        remaining_color = color
                        break
                
                if remaining_color:
                    print(f"Color: {self.colorize(remaining_color.upper(), remaining_color)}")
                
                # Use AI to name the final category based on the 4 remaining words
                final_category_name = None
                final_explanation = None
                final_prompt = f"""These 4 words form the final category in a NYT Connections puzzle: {', '.join(game_state.remaining_words)}

What do these words have in common? Return ONLY a JSON object with this structure:
{{
"category": "brief category name",
"explanation": "clear explanation of why these words belong together"
}}"""

                print()
                # Create a more visually appealing timing display
                time_text = f"⏱️  Thinking Time Before Finding Final Category: {self.total_thinking_time:.1f} seconds"
                colored_time_text = self.colorize(time_text, 'bright_yellow')
                print(self.create_box(colored_time_text))
                print()
                
                final_suggestion = self.call_openai_api(final_prompt)
                if final_suggestion:
                    final_category_name = final_suggestion['category']
                    final_explanation = final_suggestion['explanation']
                    print(f"\n{self.colorize('🤖', 'bold')} AI suggests: {self.colorize(final_category_name, 'cyan')}")
                    print(f"Explanation: {final_explanation}")
                else:
                    final_category_name = "(error when attempting to name final category)"
                    final_explanation = "(error when attempting to name final category)"
                    print(f"\n{self.colorize('❌', 'red')} {self.colorize('Error: Could not get AI to name the final category', 'red')}")
                
                # Add final category to solved groups with proper field separation
                final_group_data = {
                    'words': game_state.remaining_words.copy(),
                    'category': final_category_name or "(did not ask AI to name category)",  # Store AI-derived category
                    'explanation': final_explanation or "(did not ask AI to name category)",  # Store AI-derived explanation
                    'color': remaining_color  # Store the color separately
                }
                game_state.solved_groups.append(final_group_data)
                
                # Clear remaining words
                game_state.remaining_words.clear()
                
                # Mark puzzle as solved
                print(f"\n{self.colorize('🎉', 'green')} {self.colorize('Puzzle solved!', 'green')}")
                break
            
            # Create prompt and call API
            prompt = self.create_prompt(game_state)
            suggestion = self.call_openai_api(prompt)
            
            if suggestion is None:
                max_retries = 4  # Maximum number of retry attempts
                retry_count = 0
                retry_delay = 1  # Initial delay in seconds
                
                while retry_count < max_retries:
                    print(f"❌ Failed to get suggestion from API. Retrying in {retry_delay} seconds... (Attempt {retry_count + 1}/{max_retries})")
                    time.sleep(retry_delay)
                    suggestion = self.call_openai_api(prompt)
                    if suggestion is not None:
                        break
                    retry_count += 1
                    retry_delay *= 2  # Exponential backoff
                
                if suggestion is None:
                    print("❌ Failed to get suggestion from API after multiple retries. Exiting...")
                    sys.exit(1)
            
            # Display suggestion and get feedback
            self.display_suggestion(suggestion, attempt_number)
            accepted, category, was_one_off = self.get_user_feedback()
            
            # Update game state
            self.update_game_state(game_state, suggestion, accepted, category, was_one_off)
            
            attempt_number += 1
            
            # Check if we've solved all groups
            if len(game_state.remaining_words) == 0:
                print(f"\n{self.colorize('🎉', 'green')} {self.colorize('All groups solved!', 'green')}")
                break
        
        # Display final results
        self.display_final_results(game_state)


def main():
    """Main entry point."""
    try:
        args = parse_arguments()
        
        # Load words based on arguments
        if args.file:
            words = load_words_from_file(args.file)
        else:
            words = load_words_from_args(args.words)
        
        # Create solver with debug mode
        solver = NYTConnectionsSolver(debug_mode=args.debug)
        
        # Run the solver
        solver.run(words)
        
    except KeyboardInterrupt:
        print("\n\n👋 Goodbye!")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
