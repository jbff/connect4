#!/usr/bin/env python3
"""
NYT Connections Co-solver
A Python CLI tool that helps solve NYT Connections puzzles using OpenAI API.

This program takes 16 words from a NYT Connections puzzle and uses AI to
suggest conceptual groups of 4 words at a time, helping users solve the puzzle.

Usage:
    python nyt_connections_solver.py word1,word2,word3,...,word16
    python nyt_connections_solver.py --file words.txt
    python nyt_connections_solver.py --file words.txt --thinking
"""

import os
import sys
import json
import requests
import argparse
import time
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime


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
  python nyt_connections_solver.py --file words.txt --thinking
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
        
        # ANSI color codes for better output
        self.colors = {
            'red': '\033[91m',
            'green': '\033[92m',
            'yellow': '\033[93m',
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
    
    def show_thinking_progress(self):
        """Show thinking progress indicator."""
        print("🤔 Thinking...", end="", flush=True)
    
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
            
            response = requests.post(
                self.base_url,
                headers=self.headers,
                json=payload,
                timeout=120
            )
            
            # Calculate thinking time and update progress
            thinking_time = time.time() - start_time
            self.total_thinking_time += thinking_time  # Add to total
            print(f" (thought for {thinking_time:.1f} seconds)")
            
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
            print(f"❌ API request failed: {e}")
            return None
        except Exception as e:
            print(f"❌ Unexpected error: {e}")
            return None
    
    def display_suggestion(self, suggestion: Dict, attempt_number: int) -> None:
        """Display the AI suggestion to the user."""
        print(f"\n{self.colorize(f'🤖 Suggestion #{attempt_number}', 'bold')}")
        print("-" * 30)
        print(f"Group: {self.colorize(', '.join(suggestion['group']), 'cyan')}")
        print(f"Category: {self.colorize(suggestion['category'], 'yellow')}")
        print(f"Explanation: {suggestion['explanation']}")
        print("-" * 30)
    
    def get_user_feedback(self) -> Tuple[bool, Optional[str], bool]:
        """Get user feedback on the suggestion."""
        while True:
            response = input("\nHow did this group work?\n"
                           "yellow/green/blue/purple = correct (color indicates difficulty)\n"
                           "no = completely wrong\n"
                           "one = wrong but only off by one word\n"
                           "Response: ").strip().lower()
            
            if response in ['yellow', 'green', 'blue', 'purple']:
                return True, response.capitalize(), False
            elif response in ['no', 'n']:
                return False, None, False
            elif response in ['one', '1']:
                return False, None, True  # One-off attempt
            else:
                print("❌ Please enter: yellow, green, blue, purple, no, or one")
    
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
            
            print(f"✅ Group accepted! {len(game_state.remaining_words)} words remaining.")
        else:
            # Track the failed attempt
            game_state.failed_attempts += 1
            game_state.previous_guesses.append(suggestion['group'])
            
            if was_one_off:
                game_state.one_off_count += 1  # Track for AI feedback
                game_state.one_off_attempts.append(suggestion['group'])  # Track the words
                print(f"⚠️  Group was close but off by one word. Failed attempts: {game_state.failed_attempts}/{game_state.max_failed_attempts}")
            else:
                print(f"❌ Group rejected. Failed attempts: {game_state.failed_attempts}/{game_state.max_failed_attempts}")
    
    def display_final_results(self, game_state: GameState) -> None:
        """Display the final results of the game."""
        print(f"\n{self.colorize('🎉 Game Complete!', 'bold')}")
        print("=" * 50)
        
        if game_state.solved_groups:
            print(f"{self.colorize('🏆 SOLVED GROUPS:', 'bold')}")
            print()
            
            for i, group in enumerate(game_state.solved_groups, 1):
                # Use stored color or determine from category name
                stored_color = group.get('color')
                if stored_color:
                    # Use stored color
                    if stored_color == 'yellow':
                        color_emoji = "🟡"
                    elif stored_color == 'green':
                        color_emoji = "🟢"
                    elif stored_color == 'blue':
                        color_emoji = "🔵"
                    elif stored_color == 'purple':
                        color_emoji = "🟣"
                    else:
                        color_emoji = "⚪"  # fallback
                else:
                    # Fallback to parsing category name (for backward compatibility)
                    category_lower = group['category'].lower()
                    if "yellow" in category_lower:
                        color_emoji = "🟡"
                    elif "green" in category_lower:
                        color_emoji = "🟢"
                    elif "blue" in category_lower:
                        color_emoji = "🔵"
                    elif "purple" in category_lower:
                        color_emoji = "🟣"
                    else:
                        color_emoji = "⚪"  # fallback
                
                print(f"{color_emoji} {self.colorize(f'Group {i}:', 'bold')} {', '.join(group['words'])}")
                print(f"   {self.colorize('Category:', 'cyan')} {group['category']}")
                print(f"   {self.colorize('Explanation:', 'yellow')} {group['explanation']}")
                print()
        
        if game_state.remaining_words:
            print(f"{self.colorize('❌ Unsolved words:', 'red')} {', '.join(game_state.remaining_words)}")
            print()
        
        # Stats section
        print(f"{self.colorize('📊 STATS:', 'bold')}")
        print(f"   {self.colorize('Total groups solved:', 'green')} {len(game_state.solved_groups)}")
        print(f"   {self.colorize('Failed attempts:', 'red')} {game_state.failed_attempts}")
        print(f"   {self.colorize('Total thinking time:', 'cyan')} {self.total_thinking_time:.1f} seconds")
        
        if game_state.failed_attempts >= game_state.max_failed_attempts:
            print(f"\n{self.colorize('⚠️  Maximum failed attempts reached!', 'yellow')}")
        elif len(game_state.solved_groups) == 4:
            print(f"\n{self.colorize('🎯 Perfect solve! All groups found!', 'green')}")
    
    def play_again(self) -> bool:
        """Ask if the user wants to play again."""
        while True:
            response = input("\nWould you like to solve another puzzle? (yes/no): ").strip().lower()
            if response in ['yes', 'y']:
                return True
            elif response in ['no', 'n']:
                return False
            else:
                print("❌ Please enter 'yes' or 'no'.")
    
    def run(self, words: List[str]):
        """Main game loop."""
        print(self.colorize("🎯 NYT Connections Co-solver", "bold"))
        print("=" * 40)
        
        # Initialize game state
        game_state = GameState(
            remaining_words=words.copy(),
            solved_groups=[],
            failed_attempts=0
        )
        
        print(f"✅ Got {len(words)} words. Let's start solving!")
        print(f"Words: {', '.join(words)}")
        print()
        
        attempt_number = 1
        
        # Main game loop
        while (len(game_state.remaining_words) >= 4 and 
               game_state.failed_attempts < game_state.max_failed_attempts):
            
            print(f"\n{self.colorize(f'Round {attempt_number}', 'bold')}")
            print(f"Words remaining: {len(game_state.remaining_words)}")
            print(f"Words: {', '.join(game_state.remaining_words)}")
            
            # Check if we have exactly 4 words left (final category)
            if len(game_state.remaining_words) == 4:
                print(f"\n{self.colorize('🎯 Final Category!', 'bold')}")
                print(f"Remaining words: {', '.join(game_state.remaining_words)}")
                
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
                
                # Ask user if they want to get the category name from AI
                final_category_name = None
                final_explanation = None
                while True:
                    choice = input("\nWould you like the AI to name this category? (yes/no): ").strip().lower()
                    if choice in ['yes', 'y']:
                        # Get category name from AI
                        final_prompt = f"""These 4 words form the final category in a NYT Connections puzzle: {', '.join(game_state.remaining_words)}

What do these words have in common? Return ONLY a JSON object with this structure:
{{
    "category": "brief category name",
    "explanation": "clear explanation of why these words belong together"
}}"""
                        
                        final_suggestion = self.call_openai_api(final_prompt)
                        if final_suggestion:
                            final_category_name = final_suggestion['category']
                            final_explanation = final_suggestion['explanation']
                            print(f"\n🤖 AI suggests: {self.colorize(final_category_name, 'cyan')}")
                            print(f"Explanation: {final_explanation}")
                        else:
                            final_category_name = "(error when attempting to name final category)"
                            final_explanation = "(error when attempting to name final category)"
                            print(f"\n❌ {self.colorize('Error: Could not get AI to name the final category', 'red')}")
                        break
                    elif choice in ['no', 'n']:
                        print("✅ Puzzle solved! Final category left unnamed.")
                        break
                    else:
                        print("❌ Please enter 'yes' or 'no'.")
                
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
                print(self.colorize("🎉 Puzzle solved!", "green"))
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
                print(self.colorize("🎉 All groups solved!", "green"))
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