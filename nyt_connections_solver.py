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
import textwrap
import re
from dataclasses import dataclass, field
from typing import Callable, List, Dict, Optional, Tuple


class NonRetryableAPIError(Exception):
    """Raised when the API returns a non-transient error (e.g., 401/403/400)."""


@dataclass
class GameState:
    """Represents the current state of the Connections game."""
    remaining_words: List[str]
    solved_groups: List[Dict[str, object]]
    failed_attempts: int
    one_off_count: int = 0  # Track one-offs separately for AI feedback
    previous_guesses: List[List[str]] = field(default_factory=list)
    one_off_attempts: List[List[str]] = field(default_factory=list)
    max_failed_attempts: int = 4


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

    parser.add_argument(
        '--model',
        default=os.environ.get("OPENAI_MODEL", "gpt-6-luna"),
        help='OpenAI model to use (default: OPENAI_MODEL env var or gpt-6-luna)'
    )
    parser.add_argument('--debug', action='store_true',
                        help='Enable debug output')

    return parser.parse_args()


def _validate_word_list(raw_words: List[str]) -> List[str]:
    """Normalize and validate that exactly 16 unique non-empty words were provided."""
    words = [word.strip().lower() for word in raw_words if word.strip()]

    if len(words) != 16:
        raise ValueError(f"Expected 16 words, got {len(words)}")

    seen = set()
    duplicates = []
    for word in words:
        if word in seen and word not in duplicates:
            duplicates.append(word)
        seen.add(word)

    if duplicates:
        raise ValueError(f"Duplicate words found: {', '.join(duplicates)}")

    return words


def load_words_from_file(file_path: str) -> List[str]:
    """Load words from file, auto-detecting format."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read().strip()

        if ',' in content:
            raw_words = content.split(',')
        else:
            raw_words = content.split('\n')

        return _validate_word_list(raw_words)

    except FileNotFoundError:
        print(f"❌ Error: File '{file_path}' not found")
        sys.exit(1)
    except ValueError as e:
        print(f"❌ Error: {e}")
        sys.exit(1)


def load_words_from_args(words_arg: str) -> List[str]:
    """Load words from command line argument."""
    try:
        return _validate_word_list(words_arg.split(','))
    except ValueError as e:
        print(f"❌ Error: {e}")
        sys.exit(1)


class NYTConnectionsSolver:
    """Main class for the NYT Connections co-solver."""

    ANSI_RE = re.compile(r'\x1b\[[0-9;]*m')

    def __init__(self, model: str = "gpt-6-luna", debug_mode: bool = False):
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

        self.model = model
        self.debug_mode = debug_mode
        self.total_thinking_time = 0.0  # Track total thinking time

        # ANSI color codes for better output
        self.colors = {
            'red': '\033[91m',
            'green': '\033[92m',
            'yellow': '\033[93m',
            'bright_yellow': '\033[93;1m',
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

    def _strip_ansi(self, text: str) -> str:
        """Strip ANSI escape sequences to compute visible string length."""
        return self.ANSI_RE.sub('', text)

    def render_box(self, lines: List[str], width: Optional[int] = None, separator_after_first: bool = False) -> str:
        """Render a Unicode box around lines, accounting for ANSI escape codes."""
        clean_lengths = [len(self._strip_ansi(line)) for line in lines]
        box_width = max(clean_lengths, default=0)
        if width is not None:
            box_width = max(box_width, width)

        output = ["┌" + "─" * (box_width + 2) + "┐"]
        for idx, line in enumerate(lines):
            visible_len = len(self._strip_ansi(line))
            padding = " " * max(0, box_width - visible_len)
            output.append(f"│ {line}{padding} │")
            if separator_after_first and idx == 0 and len(lines) > 1:
                output.append("├" + "─" * (box_width + 2) + "┤")
        output.append("└" + "─" * (box_width + 2) + "┘")
        return "\n".join(output)

    def create_box(self, content: str, width: Optional[int] = None) -> str:
        """Create a nicely formatted box around content."""
        return self.render_box(content.split('\n'), width=width)

    def _wrap_text(self, text: str, width: int = 80) -> None:
        """Wrap text to specified width, breaking at word boundaries."""
        print(textwrap.fill(text, width=width, initial_indent="   ", subsequent_indent="   "))

    def display_current_game_state(self, game_state: GameState, attempt_number: int) -> None:
        """Display the current game state in a visually appealing way."""
        print("\n" + "═" * 80)
        print(f"\n{self.colorize('🎮', 'bold')} {self.colorize(f'Round {attempt_number}', 'underline')}")

        # Display found categories grouped by color
        if game_state.solved_groups:
            print(f"\n{self.colorize('✅ Found Categories:', 'bold')}")

            color_info = {
                'yellow': {'emoji': '🟡', 'name': 'Yellow', 'color_code': 'yellow'},
                'green': {'emoji': '🟢', 'name': 'Green', 'color_code': 'green'},
                'blue': {'emoji': '🔵', 'name': 'Blue', 'color_code': 'blue'},
                'purple': {'emoji': '🟣', 'name': 'Purple', 'color_code': 'purple'}
            }

            for i, group in enumerate(game_state.solved_groups, 1):
                stored_color = (group.get('color') or '').lower()
                if stored_color in color_info:
                    color_data = color_info[stored_color]
                    words_text = ', '.join(group['words'])
                    category_name = f"{color_data['name']} Category:"
                    print(f"{color_data['emoji']} {self.colorize(category_name, color_data['color_code'])} {self.colorize(words_text, color_data['color_code'])}")
                else:
                    words_text = ', '.join(group['words'])
                    print(f"⚪ {self.colorize(f'Group {i}:', 'cyan')} {words_text}")

        # Display remaining words in an aligned 4-column grid
        if game_state.remaining_words:
            print(f"\n{self.colorize('🔍 Remaining Words:', 'underline')} {self.colorize(f'({len(game_state.remaining_words)} left)', 'cyan')}")

            col_width = max((len(w) for w in game_state.remaining_words), default=10) + 4
            words_per_line = 4
            for i in range(0, len(game_state.remaining_words), words_per_line):
                line_words = game_state.remaining_words[i:i + words_per_line]
                formatted_words = []
                for word in line_words:
                    colored = f"{self.colorize('•', 'cyan')} {self.colorize(word, 'bold')}"
                    pad = " " * max(0, col_width - (len(word) + 2))
                    formatted_words.append(f"{colored}{pad}")

                print("  " + "  ".join(formatted_words).rstrip())
        else:
            print(f"\n{self.colorize('🎉 All words categorized!', 'green')}")

    def show_thinking_progress(self):
        """Show thinking progress indicator with animated dots."""
        print(f"\n{self.colorize('🤔', 'yellow')} {self.colorize('Thinking', 'bold')}", end="", flush=True)

    def animate_thinking_dots(self, duration: float, stop_event: threading.Event) -> threading.Thread:
        """Show animated dots while thinking until stop_event is set."""
        def animate():
            dots = [".", "..", "...", "...."]
            start_time = time.time()
            i = 0
            while not stop_event.is_set() and time.time() - start_time < duration:
                current_dots = dots[i % len(dots)]
                padding = " " * (4 - len(current_dots))
                print(f"\r{self.colorize('🤔', 'yellow')} {self.colorize('Thinking', 'bold')}{current_dots}{padding}", end="", flush=True)
                stop_event.wait(0.5)
                i += 1

        animation_thread = threading.Thread(target=animate, daemon=True)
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
        """Make a call to the OpenAI API and return the parsed JSON response."""
        payload = {
            "model": self.model,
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
            "max_completion_tokens": 4000,
            "response_format": {"type": "json_object"}
        }

        if self.debug_mode:
            print(f"🔍 Debug: Full payload: {json.dumps(payload, indent=2)}")

        stop_event = threading.Event()
        animation_thread = None

        try:
            if self.debug_mode:
                print(f"🔍 Debug: Making API request to {self.base_url}")
                print(f"🔍 Debug: Model: {payload['model']}")
                print(f"🔍 Debug: Payload keys: {list(payload.keys())}")

            start_time = time.time()
            self.show_thinking_progress()
            animation_thread = self.animate_thinking_dots(120, stop_event)

            response = requests.post(
                self.base_url,
                headers=self.headers,
                json=payload,
                timeout=120
            )

            stop_event.set()
            animation_thread.join(timeout=1.0)

            thinking_time = time.time() - start_time
            self.total_thinking_time += thinking_time
            print(f"\r{self.colorize('🤔', 'yellow')} {self.colorize('Thinking', 'bold')} (thought for {thinking_time:.1f} seconds)    ")

            if response.status_code != 200:
                if self.debug_mode:
                    print(f"🔍 Debug: Response status: {response.status_code}")
                    print(f"🔍 Debug: Response headers: {dict(response.headers)}")
                    print(f"🔍 Debug: Response body: {response.text}")
                print(f"❌ API request failed: {response.status_code}")
                print(f"Response: {response.text}")
                if 400 <= response.status_code < 500 and response.status_code != 429:
                    raise NonRetryableAPIError(f"HTTP {response.status_code}: {response.text}")
                return None

            if self.debug_mode:
                print(f"🔍 Debug: Response status: {response.status_code}")
                print(f"🔍 Debug: Full response: {response.text}")

            result = response.json()
            if self.debug_mode:
                print(f"🔍 Debug: Full result structure: {json.dumps(result, indent=2)}")

            choices = result.get('choices')
            if not isinstance(choices, list) or not choices:
                print("❌ Error: API response missing 'choices'")
                return None

            content = choices[0].get('message', {}).get('content')
            if not isinstance(content, str) or not content.strip():
                print("❌ Error: API returned empty content")
                return None

            content = content.strip()
            if self.debug_mode:
                print(f"🔍 Debug: Raw API response content: {content}")
                print(f"🔍 Debug: Content length: {len(content)}")

            try:
                if content.startswith("```json"):
                    content = content[7:]
                elif content.startswith("```"):
                    content = content[3:]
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

        except NonRetryableAPIError:
            raise
        except requests.exceptions.RequestException as e:
            stop_event.set()
            if animation_thread is not None:
                animation_thread.join(timeout=1.0)
            print(f"\r❌ API request failed: {e}    ")
            return None
        except Exception as e:
            stop_event.set()
            if animation_thread is not None:
                animation_thread.join(timeout=1.0)
            print(f"\r❌ Unexpected error: {e}    ")
            return None
        finally:
            stop_event.set()

    def _validate_suggestion(self, data: Optional[Dict], remaining_words: List[str]) -> Optional[Dict]:
        """Validate and normalize a 4-word group suggestion from the API."""
        if not isinstance(data, dict):
            return None

        group = data.get('group')
        category = data.get('category')
        explanation = data.get('explanation')

        if not isinstance(group, list) or len(group) != 4:
            print("⚠️  API returned a group without 4 words; retrying...")
            return None
        if not isinstance(category, str) or not category.strip():
            print("⚠️  API returned an empty category; retrying...")
            return None
        if not isinstance(explanation, str) or not explanation.strip():
            print("⚠️  API returned an empty explanation; retrying...")
            return None

        normalized_group = [str(w).strip().lower() for w in group]
        if len(set(normalized_group)) != 4:
            print("⚠️  API returned duplicate words in group; retrying...")
            return None

        remaining_set = set(remaining_words)
        invalid_words = [w for w in normalized_group if w not in remaining_set]
        if invalid_words:
            print(f"⚠️  API suggested words not in remaining puzzle ({', '.join(invalid_words)}); retrying...")
            return None

        return {
            'group': normalized_group,
            'category': category.strip(),
            'explanation': explanation.strip()
        }

    def _validate_final_suggestion(self, data: Optional[Dict]) -> Optional[Dict]:
        """Validate the final category naming response from the API."""
        if not isinstance(data, dict):
            return None
        category = data.get('category')
        explanation = data.get('explanation')
        if not isinstance(category, str) or not category.strip():
            return None
        if not isinstance(explanation, str) or not explanation.strip():
            return None
        return {
            'category': category.strip(),
            'explanation': explanation.strip()
        }

    def _call_with_retries(
        self,
        prompt: str,
        validator: Callable[[Optional[Dict]], Optional[Dict]],
        max_retries: int = 4
    ) -> Optional[Dict]:
        """Call OpenAI API with exponential backoff for transient or invalid responses."""
        retry_delay = 1
        for attempt in range(max_retries + 1):
            raw = self.call_openai_api(prompt)
            validated = validator(raw)
            if validated is not None:
                return validated

            if attempt < max_retries:
                print(f"❌ Failed to get valid suggestion from API. Retrying in {retry_delay} seconds... (Attempt {attempt + 1}/{max_retries})")
                time.sleep(retry_delay)
                retry_delay *= 2

        return None
    
    def display_suggestion(self, suggestion: Dict, attempt_number: int) -> None:
        """Display the AI suggestion to the user."""
        print(f"\n{self.colorize('🤖', 'bold')} {self.colorize(f'AI Suggestion #{attempt_number}', 'bold')}")

        group_colored = f"{self.colorize('🎯 Group:', 'cyan')} {self.colorize(', '.join(suggestion['group']), 'cyan')}"
        category_colored = f"{self.colorize('📝 Category:', 'yellow')} {self.colorize(suggestion['category'], 'yellow')}"

        print(self.render_box([group_colored, category_colored]))

        print(f"\n{self.colorize('💡', 'green')} {self.colorize('Explanation:', 'bold')}")
        self._wrap_text(suggestion['explanation'], width=80)

    def get_user_feedback(self) -> Tuple[bool, Optional[str], bool]:
        """Get user feedback on the suggestion."""
        while True:
            print(f"\n{self.colorize('❓', 'bold')} {self.colorize('How did this group work?', 'bold')}")
            print()

            print(f"  {self.colorize('✅ CORRECT:', 'green')}")
            print(f"    {self.colorize('🟡', 'yellow')} [Y]ellow  {self.colorize('🟢', 'green')} [G]reen  {self.colorize('🔵', 'blue')} [B]lue  {self.colorize('🟣', 'purple')} [P]urple")
            print(f"    {self.colorize('(color indicates difficulty)', 'cyan')}")
            print()
            print(f"  {self.colorize('❌ INCORRECT:', 'red')}")
            print(f"    {self.colorize('❌', 'red')} [N]o = {self.colorize('completely wrong', 'red')}")
            print(f"    {self.colorize('⚠️', 'yellow')} [1]/[O]ne = {self.colorize('wrong but only off by one word', 'yellow')}")
            print()

            try:
                response = input(f"{self.colorize('Response:', 'bold')} ").strip().lower()
            except EOFError as exc:
                raise KeyboardInterrupt from exc

            if response in ['yellow', 'green', 'blue', 'purple', 'y', 'g', 'b', 'p']:
                color_map = {'y': 'yellow', 'g': 'green', 'b': 'blue', 'p': 'purple'}
                color = color_map.get(response, response)
                return True, color.capitalize(), False
            elif response in ['no', 'n']:
                return False, None, False
            elif response in ['one', '1', 'o']:
                return False, None, True
            else:
                print(f"\n{self.colorize('❌', 'red')} Please enter: [Y]ellow, [G]reen, [B]lue, [P]urple, [N]o, [1]/[O]ne")

    def update_game_state(self, game_state: GameState, suggestion: Dict,
                          accepted: bool, category: Optional[str] = None, was_one_off: bool = False) -> None:
        """Update the game state based on user feedback."""
        if accepted:
            group_data = {
                'words': suggestion['group'],
                'category': suggestion['category'],
                'explanation': suggestion['explanation'],
                'color': category.lower() if category else None
            }
            game_state.solved_groups.append(group_data)

            for word in suggestion['group']:
                if word in game_state.remaining_words:
                    game_state.remaining_words.remove(word)

            print(f"\n{self.colorize('✅', 'green')} {self.colorize('Group accepted!', 'green')} {self.colorize(f'{len(game_state.remaining_words)} words remaining', 'cyan')}")
        else:
            game_state.failed_attempts += 1
            game_state.previous_guesses.append(suggestion['group'])

            if was_one_off:
                game_state.one_off_count += 1
                game_state.one_off_attempts.append(suggestion['group'])
                print(f"\n{self.colorize('⚠️', 'yellow')} {self.colorize('Group was close but off by one word!', 'yellow')} {self.colorize(f'Failed attempts: {game_state.failed_attempts}/{game_state.max_failed_attempts}', 'red')}")
            else:
                print(f"\n{self.colorize('❌', 'red')} {self.colorize('Group rejected.', 'red')} {self.colorize(f'Failed attempts: {game_state.failed_attempts}/{game_state.max_failed_attempts}', 'red')}")

    def _wrap_labeled_line(self, label: str, label_color: str, text: str, max_width: int = 80) -> List[str]:
        """Wrap a labeled line so each wrapped line fits within max_width visible characters."""
        prefix_plain = f"{label}: "
        available = max(20, max_width - len(prefix_plain))
        wrapped = textwrap.wrap(text, width=available) or [""]
        lines = [f"{self.colorize(label + ':', label_color)} {wrapped[0]}"]
        indent = " " * len(prefix_plain)
        for cont in wrapped[1:]:
            lines.append(f"{indent}{cont}")
        return lines

    def display_final_results(self, game_state: GameState) -> None:
        """Display the final results of the game."""
        print(f"\n{self.colorize('🎉', 'bold')} {self.colorize('Game Complete!', 'bold')}")
        print("═" * 60)

        color_meta = {
            'yellow': ("🟡", "Yellow"),
            'green': ("🟢", "Green"),
            'blue': ("🔵", "Blue"),
            'purple': ("🟣", "Purple"),
        }

        if game_state.solved_groups:
            print(f"\n{self.colorize('🏆', 'bold')} {self.colorize('SOLVED GROUPS:', 'bold')}")
            print()

            for group in game_state.solved_groups:
                stored_color = (group.get('color') or '').lower()
                if stored_color in color_meta:
                    color_emoji, color_name = color_meta[stored_color]
                else:
                    category_lower = group['category'].lower()
                    color_emoji, color_name = next(
                        (meta for key, meta in color_meta.items() if key in category_lower),
                        ("⚪", "Unknown")
                    )

                words_text = ', '.join(group['words'])
                group_header = f"{color_emoji} {color_name} Group: {words_text}"
                box_lines = [self.colorize(group_header, 'bold')]
                box_lines.extend(self._wrap_labeled_line('Category', 'cyan', group['category'], max_width=80))
                box_lines.extend(self._wrap_labeled_line('Explanation', 'yellow', group['explanation'], max_width=80))

                print(self.render_box(box_lines, separator_after_first=True))
                print()

        if game_state.remaining_words:
            print(f"\n{self.colorize('❌', 'red')} {self.colorize('Unsolved words:', 'bold')} {self.colorize(', '.join(game_state.remaining_words), 'bold')}")
            print()

        print(f"{self.colorize('📊', 'bold')} {self.colorize('STATS:', 'bold')}")
        stats_lines = [
            f"{self.colorize('Total groups solved:', 'green')} {len(game_state.solved_groups):>2}",
            f"{self.colorize('Failed attempts:', 'red')} {game_state.failed_attempts:>2}",
            f"{self.colorize('Thinking time:', 'cyan')} {self.total_thinking_time:>5.1f}s"
        ]
        print(self.render_box(stats_lines))

        if game_state.failed_attempts >= game_state.max_failed_attempts:
            print(f"\n{self.colorize('⚠️', 'yellow')} {self.colorize('Maximum failed attempts reached!', 'yellow')}")
        elif len(game_state.solved_groups) == 4:
            print(f"\n{self.colorize('🎯', 'green')} {self.colorize('Perfect solve! All groups found!', 'green')}")

    def run(self, words: List[str]):
        """Main game loop."""
        print(f"\n{self.colorize('🎯', 'bold')} {self.colorize('NYT Connections Co-solver', 'bold')}")
        print("═" * 60)

        game_state = GameState(
            remaining_words=words.copy(),
            solved_groups=[],
            failed_attempts=0
        )

        start_text = "Let's start solving!"
        print(f"\n{self.colorize('✅', 'green')} {self.colorize('Got', 'green')} {self.colorize(f'{len(words)} words', 'cyan')}. {self.colorize(start_text, 'bold')}")

        attempt_number = 1

        while (len(game_state.remaining_words) >= 4 and
               game_state.failed_attempts < game_state.max_failed_attempts):

            self.display_current_game_state(game_state, attempt_number)

            # Check if we have exactly 4 words left (final category)
            if len(game_state.remaining_words) == 4:
                print(f"\n{self.colorize('🎯', 'bold')} {self.colorize('Final Category!', 'bold')}")
                print(f"{self.colorize('🔍', 'cyan')} {self.colorize('Last 4 Words:', 'bold')} {self.colorize(', '.join(game_state.remaining_words), 'bold')}")

                colors_used = [(group.get('color') or '').lower() for group in game_state.solved_groups if group.get('color')]
                available_colors = ['yellow', 'green', 'blue', 'purple']
                remaining_color = next((c for c in available_colors if c not in colors_used), None)

                if remaining_color:
                    print(f"Color: {self.colorize(remaining_color.upper(), remaining_color)}")

                final_prompt = f"""These 4 words form the final category in a NYT Connections puzzle: {', '.join(game_state.remaining_words)}

What do these words have in common? Return ONLY a JSON object with this structure:
{{
"category": "brief category name",
"explanation": "clear explanation of why these words belong together"
}}"""

                print()
                time_text = f"⏱️  Thinking Time Before Finding Final Category: {self.total_thinking_time:.1f} seconds"
                print(self.create_box(self.colorize(time_text, 'bright_yellow')))
                print()

                final_suggestion = self._call_with_retries(final_prompt, self._validate_final_suggestion)
                if final_suggestion:
                    final_category_name = final_suggestion['category']
                    final_explanation = final_suggestion['explanation']
                    print(f"\n{self.colorize('🤖', 'bold')} AI suggests: {self.colorize(final_category_name, 'cyan')}")
                    print(f"Explanation: {final_explanation}")
                else:
                    final_category_name = "(error when attempting to name final category)"
                    final_explanation = "(error when attempting to name final category)"
                    print(f"\n{self.colorize('❌', 'red')} {self.colorize('Error: Could not get AI to name the final category', 'red')}")

                final_group_data = {
                    'words': game_state.remaining_words.copy(),
                    'category': final_category_name,
                    'explanation': final_explanation,
                    'color': remaining_color
                }
                game_state.solved_groups.append(final_group_data)
                game_state.remaining_words.clear()

                print(f"\n{self.colorize('🎉', 'green')} {self.colorize('Puzzle solved!', 'green')}")
                break

            prompt = self.create_prompt(game_state)
            suggestion = self._call_with_retries(
                prompt,
                lambda raw: self._validate_suggestion(raw, game_state.remaining_words)
            )

            if suggestion is None:
                print("❌ Failed to get valid suggestion from API after multiple retries. Exiting...")
                sys.exit(1)

            self.display_suggestion(suggestion, attempt_number)
            accepted, category, was_one_off = self.get_user_feedback()
            self.update_game_state(game_state, suggestion, accepted, category, was_one_off)

            attempt_number += 1

            if len(game_state.remaining_words) == 0:
                print(f"\n{self.colorize('🎉', 'green')} {self.colorize('All groups solved!', 'green')}")
                break

        self.display_final_results(game_state)


def main():
    """Main entry point."""
    try:
        args = parse_arguments()

        if args.file:
            words = load_words_from_file(args.file)
        else:
            words = load_words_from_args(args.words)

        solver = NYTConnectionsSolver(model=args.model, debug_mode=args.debug)
        solver.run(words)

    except KeyboardInterrupt:
        print("\n\n👋 Goodbye!")
    except NonRetryableAPIError as e:
        print(f"\n❌ Non-retryable API error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
