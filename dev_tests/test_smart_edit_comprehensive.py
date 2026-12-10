"""
Comprehensive Test Suite for Smart Edit System
===============================================

All tests prefixed with 'test_smart_edit_' for easy identification and batch execution.

This test suite covers:
1. Direct operations (no AI): delete, insert, replace, format
2. Phrase localization with various text types
3. Text normalization (typographic chars, Unicode)
4. Counted phrase format parsing and validation
5. AI-assisted editing operations
6. Edge cases: short texts, long texts, special chars, markdown, HTML

Usage:
    # Run all smart_edit tests:
    python dev_tests/test_smart_edit_comprehensive.py

    # Run with external text file(s):
    python dev_tests/test_smart_edit_comprehensive.py --file "path/to/text.txt"
    python dev_tests/test_smart_edit_comprehensive.py --file "path/to/file1.txt" --file "path/to/file2.txt"

    # Run specific test categories:
    python dev_tests/test_smart_edit_comprehensive.py --category direct
    python dev_tests/test_smart_edit_comprehensive.py --category localization
    python dev_tests/test_smart_edit_comprehensive.py --category ai
    python dev_tests/test_smart_edit_comprehensive.py --category edge

    # Under pytest, the AI-assisted tests make real provider calls, which cost
    # money, so they are opt-in (marker ``integration``, deselected by default):
    pytest -m integration dev_tests/test_smart_edit_comprehensive.py
"""

import argparse
import asyncio
import os
import sys
import time
import traceback
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional

import pytest

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Global list of external test files (populated via --file argument)
EXTERNAL_TEST_FILES: List[str] = []

# =============================================================================
# IMPORTS FROM SMART_EDIT
# =============================================================================

from smart_edit import (
    SmartTextEditor,
    TargetMode,
    TargetScope,
    TextTarget,
    build_word_map,
    find_optimal_phrase_length,
    locate_by_markers,
    locate_by_word_indices,
    normalize_for_matching,
    normalize_source_text,
)

# =============================================================================
# TEST RESULT TRACKING
# =============================================================================

class TestStatus(Enum):
    __test__ = False

    PASS = "PASS"
    FAIL = "FAIL"
    SKIP = "SKIP"
    ERROR = "ERROR"


@dataclass
class TestResult:
    __test__ = False

    name: str
    status: TestStatus
    message: str = ""
    duration_ms: float = 0
    details: Optional[Dict] = None


class TestRunner:
    """Tracks and reports test results."""

    __test__ = False

    def __init__(self):
        self.results: List[TestResult] = []
        self.current_category = ""

    def add_result(self, result: TestResult):
        self.results.append(result)
        status_icon = {
            TestStatus.PASS: "[PASS]",
            TestStatus.FAIL: "[FAIL]",
            TestStatus.SKIP: "[SKIP]",
            TestStatus.ERROR: "[ERROR]"
        }
        icon = status_icon.get(result.status, "[????]")
        duration = f"({result.duration_ms:.0f}ms)" if result.duration_ms > 0 else ""
        print(f"  {icon} {result.name} {duration}")
        if result.message and result.status != TestStatus.PASS:
            print(f"         -> {result.message[:200]}")

    def print_summary(self):
        total = len(self.results)
        passed = sum(1 for r in self.results if r.status == TestStatus.PASS)
        failed = sum(1 for r in self.results if r.status == TestStatus.FAIL)
        errors = sum(1 for r in self.results if r.status == TestStatus.ERROR)
        skipped = sum(1 for r in self.results if r.status == TestStatus.SKIP)

        print()
        print("=" * 70)
        print(f"SUMMARY: {passed}/{total} passed, {failed} failed, {errors} errors, {skipped} skipped")
        print("=" * 70)

        if failed > 0 or errors > 0:
            print("\nFailed/Error tests:")
            for r in self.results:
                if r.status in (TestStatus.FAIL, TestStatus.ERROR):
                    print(f"  - {r.name}: {r.message[:100]}")

        return failed == 0 and errors == 0


runner = TestRunner()


# =============================================================================
# SAMPLE TEXTS FOR TESTING
# =============================================================================

# Short text (< 50 words)
TEXT_SHORT = """The quick brown fox jumps over the lazy dog. This is a simple test sentence with basic punctuation."""

# Medium text (~200 words)
TEXT_MEDIUM = """
In the heart of the ancient forest, where sunlight barely penetrated the thick canopy of leaves,
there lived a wise old owl named Prometheus. He had witnessed countless seasons pass, each bringing
its own stories and mysteries. The younger creatures of the forest often sought his counsel,
traveling from far and wide to hear his wisdom.

One autumn evening, a young rabbit named Clara approached his oak tree. She was troubled by dreams
of a golden key that seemed to unlock nothing. Prometheus listened carefully, his large amber eyes
reflecting the dying light of day.

"Dreams are not always what they seem," he said softly. "Sometimes the key is not meant to open
a door, but to remind us that some mysteries are better left unsolved. The journey of seeking
is often more valuable than the destination itself."

Clara pondered his words as she hopped back through the darkening woods. The wise owl watched
her go, knowing that understanding would come to her in time, as it always did to those who
truly listened.
"""

# Text with markdown formatting
TEXT_MARKDOWN = """
# The Art of Programming

**Programming** is not just about writing code; it's about *solving problems* creatively.

## Key Principles

1. **Keep it simple** - Complexity is the enemy of reliability
2. **Write clean code** - Your future self will thank you
3. **Test thoroughly** - Bugs are easier to prevent than to fix

### Code Example

Here's a simple function:

```python
def hello_world():
    print("Hello, World!")
```

> "Programs must be written for people to read, and only incidentally for machines to execute."
> -- Harold Abelson

---

Remember: `code` should be **readable** and *maintainable*.

[Learn more](https://example.com) about best practices.
"""

# Text with HTML
TEXT_HTML = """
<html>
<head><title>Test Document</title></head>
<body>
<h1>Welcome to Our Website</h1>
<p>This is a <strong>paragraph</strong> with <em>various</em> HTML tags.</p>
<ul>
    <li>First item</li>
    <li>Second item with <a href="https://example.com">a link</a></li>
    <li>Third item</li>
</ul>
<div class="container">
    <span style="color: red;">Styled text</span> and normal text.
</div>
<p>Contact us at <code>info@example.com</code> or call 555-1234.</p>
</body>
</html>
"""

# Text with special/typographic characters
TEXT_SPECIAL_CHARS = """
"Hello," she said -- "how are you?"

The temperature was 25C (that's 77F in American units).

Price: $19.99 (20% off!)

The cafe served croissants, pain au chocolat, and cafe creme.

Em-dash example: The result was clear--victory was inevitable.

En-dash example: The years 2020-2025 were transformative.

Ellipsis: And then... silence.

Guillemets: Le livre s'appelle <<Les Miserables>>.

Curly quotes: "She replied, 'Yes, of course!'"

Mathematical: 2 + 2 = 4, but is e^(i*pi) = -1?

Arrows: Click here -> to continue <- or go back

Bullets: * Item one * Item two * Item three

Special symbols: (c) 2024 Company Inc. (TM) (R)
"""

# Text with Unicode characters (Spanish, French, German)
TEXT_UNICODE = """
El nino corrio rapidamente hacia la montana, donde encontro un hermoso jardin lleno de flores.
La senorita pregunto: "Donde esta el bano?" y el senor respondio amablemente.

En francais: L'ete dernier, nous avons visite la cathedrale Notre-Dame. C'etait magnifique!
Le garcon a mange des crepes avec du cafe au lait.

Auf Deutsch: Der Madchen spielte im Garten wahrend ihre Bruder Fu ball spielten.
Fruhstuck in Munchen: Brotchen mit Kase und Wurst.

Mixed: The resume showed experience in Zurich, Malaga, and Koln.
"""

# Text with repetitive patterns (challenging for phrase matching)
TEXT_REPETITIVE = """
The cat sat on the mat. The cat was happy. The cat purred loudly.
The dog ran in the park. The dog was excited. The dog barked happily.
The bird flew in the sky. The bird was free. The bird sang beautifully.

In the morning, the cat sat on the mat again. In the morning, the dog ran in the park again.
In the morning, the bird flew in the sky again.

The cat sat. The dog ran. The bird flew.
The cat sat. The dog ran. The bird flew.
The cat sat. The dog ran. The bird flew.

Finally, the cat sat on the mat one last time. The dog ran in the park one last time.
The bird flew in the sky one last time.
"""

# Very long paragraph (single block)
TEXT_LONG_PARAGRAPH = """
In the vast expanse of human history, few endeavors have captured the imagination and determination of our species quite like the exploration of space, that final frontier which beckons us with its mysteries and promises, challenging us to push beyond the comfortable boundaries of our terrestrial existence and venture into the cold, silent void that surrounds our small blue planet, a world that has been our home for countless millennia but which now seems almost confining as we gaze upward at the stars and wonder what secrets they hold, what worlds orbit those distant suns, and whether somewhere out there in the cosmic darkness other beings might be looking back at us, pondering the same eternal questions that have driven philosophers and scientists and dreamers throughout the ages to seek understanding of our place in this unimaginably vast universe, where distances are measured in light-years and time itself bends and stretches according to the speed at which one travels, where black holes swallow light and neutron stars spin with such ferocity that they emit beams of radiation detectable across galaxies, where nebulae birth new stars from clouds of gas and dust that have drifted through space for billions of years, carrying within them the very atoms that would one day coalesce into planets and moons and eventually into the complex molecular structures that we call life, that miraculous phenomenon which somehow emerged from the chaos of the early universe and evolved over eons into creatures capable of contemplating their own existence and reaching out to touch the face of infinity.
"""

# Text with code and technical content
TEXT_TECHNICAL = """
## API Documentation

### Authentication

All API requests require a valid API key passed in the header:

```http
Authorization: Bearer sk-proj-abc123xyz789
Content-Type: application/json
```

### Endpoints

#### POST /api/v1/generate

Request body:
```json
{
    "model": "gpt-4o",
    "prompt": "Write a haiku about programming",
    "max_tokens": 150,
    "temperature": 0.7
}
```

Response:
```json
{
    "id": "gen-12345",
    "content": "Lines of code flow down\\nBugs emerge from the shadows\\nDebugging begins",
    "usage": {"prompt_tokens": 25, "completion_tokens": 18}
}
```

#### Error Codes

| Code | Description |
|------|-------------|
| 400  | Bad Request - Invalid parameters |
| 401  | Unauthorized - Invalid API key |
| 429  | Too Many Requests - Rate limited |
| 500  | Internal Server Error |

### Rate Limits

- Free tier: 10 requests/minute
- Pro tier: 100 requests/minute
- Enterprise: Unlimited
"""


# =============================================================================
# TEST UTILITIES
# =============================================================================

def run_test(name: str, test_func, *args, **kwargs) -> TestResult:
    """Run a single test and capture result."""
    start = time.perf_counter()
    try:
        test_func(*args, **kwargs)
        duration = (time.perf_counter() - start) * 1000
        return TestResult(name, TestStatus.PASS, duration_ms=duration)
    except pytest.skip.Exception as e:
        duration = (time.perf_counter() - start) * 1000
        return TestResult(name, TestStatus.SKIP, str(e), duration_ms=duration)
    except AssertionError as e:
        duration = (time.perf_counter() - start) * 1000
        return TestResult(name, TestStatus.FAIL, str(e) or "Assertion failed", duration_ms=duration)
    except Exception as e:
        duration = (time.perf_counter() - start) * 1000
        return TestResult(name, TestStatus.ERROR, f"{type(e).__name__}: {str(e)}", duration_ms=duration)


async def run_async_test(name: str, test_func, *args, **kwargs) -> TestResult:
    """Run an async test and capture result."""
    start = time.perf_counter()
    try:
        await test_func(*args, **kwargs)
        duration = (time.perf_counter() - start) * 1000
        return TestResult(name, TestStatus.PASS, duration_ms=duration)
    except pytest.skip.Exception as e:
        duration = (time.perf_counter() - start) * 1000
        return TestResult(name, TestStatus.SKIP, str(e), duration_ms=duration)
    except AssertionError as e:
        duration = (time.perf_counter() - start) * 1000
        return TestResult(name, TestStatus.FAIL, str(e) or "Assertion failed", duration_ms=duration)
    except Exception as e:
        duration = (time.perf_counter() - start) * 1000
        tb = traceback.format_exc()
        return TestResult(name, TestStatus.ERROR, f"{type(e).__name__}: {str(e)}\n{tb[-500:]}", duration_ms=duration)


# =============================================================================
# DIRECT OPERATION TESTS (No AI)
# =============================================================================

def test_smart_edit_direct_delete_simple():
    """Test simple text deletion."""
    editor = SmartTextEditor()
    text = "The quick brown fox jumps over the lazy dog."
    result = editor.delete(text, "brown ")

    assert result.success, f"Delete failed: {result.errors}"
    assert "brown" not in result.content_after, "Text still contains 'brown'"
    assert result.content_after == "The quick fox jumps over the lazy dog."


def test_smart_edit_direct_delete_multiple_occurrences():
    """Test deletion with multiple occurrences (should delete first exact match by default)."""
    editor = SmartTextEditor()
    text = "The cat and the dog and the bird."
    result = editor.delete(text, "the ")

    assert result.success, f"Delete failed: {result.errors}"
    assert result.content_after == "The cat and dog and the bird."


def test_smart_edit_direct_delete_not_found():
    """Test deletion of non-existent text fails cleanly without modifying content."""
    editor = SmartTextEditor()
    text = "Hello world."
    result = editor.delete(text, "xyz")

    assert not result.success
    assert result.content_after == text
    assert result.errors


def test_smart_edit_direct_replace_simple():
    """Test simple text replacement."""
    editor = SmartTextEditor()
    text = "The quick brown fox."
    result = editor.replace(text, "brown", "red")

    assert result.success, f"Replace failed: {result.errors}"
    assert result.content_after == "The quick red fox."


def test_smart_edit_direct_replace_longer():
    """Test replacement with longer text."""
    editor = SmartTextEditor()
    text = "Hello world."
    result = editor.replace(text, "world", "beautiful world of programming")

    assert result.success, f"Replace failed: {result.errors}"
    assert result.content_after == "Hello beautiful world of programming."


def test_smart_edit_direct_replace_shorter():
    """Test replacement with shorter text."""
    editor = SmartTextEditor()
    text = "The quick brown fox jumps."
    result = editor.replace(text, "quick brown fox", "cat")

    assert result.success, f"Replace failed: {result.errors}"
    assert result.content_after == "The cat jumps."


def test_smart_edit_direct_insert_after():
    """Test inserting text after a target."""
    editor = SmartTextEditor()
    text = "Hello world."
    result = editor.insert(text, " beautiful", "Hello", where="after")

    assert result.success, f"Insert failed: {result.errors}"
    assert result.content_after == "Hello beautiful world."


def test_smart_edit_direct_insert_before():
    """Test inserting text before a target."""
    editor = SmartTextEditor()
    text = "Hello world."
    result = editor.insert(text, "beautiful ", "world", where="before")

    assert result.success, f"Insert failed: {result.errors}"
    assert result.content_after == "Hello beautiful world."


def test_smart_edit_direct_format_bold():
    """Test bold formatting."""
    editor = SmartTextEditor()
    text = "This is important text."
    result = editor.format(text, "important", "bold")

    assert result.success, f"Format failed: {result.errors}"
    assert result.content_after == "This is **important** text."


def test_smart_edit_direct_format_italic():
    """Test italic formatting."""
    editor = SmartTextEditor()
    text = "This is emphasized text."
    result = editor.format(text, "emphasized", "italic")

    assert result.success, f"Format failed: {result.errors}"
    assert result.content_after == "This is *emphasized* text."


def test_smart_edit_direct_operations_preserve_other_text():
    """Test that direct operations don't modify other parts of text."""
    editor = SmartTextEditor()
    text = "Start. Middle part to edit. End."
    result = editor.replace(text, "Middle part to edit", "CHANGED")

    assert result.success, f"Replace failed: {result.errors}"
    assert result.content_after == "Start. CHANGED. End."


# =============================================================================
# PHRASE LOCALIZATION TESTS
# =============================================================================

def test_smart_edit_locate_simple_phrase():
    """Test basic phrase location."""
    text = "The quick brown fox jumps over the lazy dog."
    start_dict = {"1": "The", "2": "quick", "3": "brown"}
    end_dict = {"1": "the", "2": "lazy", "3": "dog."}
    result = locate_by_markers(text, start_dict, end_dict, expected_phrase_length=3)

    assert result is not None, "Failed to locate phrase"
    start, end = result
    assert text[start:end] == text


def test_smart_edit_locate_partial_phrase():
    """Test locating a partial segment."""
    text = "First paragraph here. Second paragraph follows nicely. Third paragraph ends."
    start_dict = {"1": "Second", "2": "paragraph", "3": "follows"}
    end_dict = {"1": "paragraph", "2": "follows", "3": "nicely."}
    result = locate_by_markers(text, start_dict, end_dict, expected_phrase_length=3)

    assert result is not None, "Failed to locate phrase"
    start, end = result
    assert text[start:end] == "Second paragraph follows nicely."


def test_smart_edit_locate_case_insensitive():
    """Test case-insensitive phrase location."""
    text = "THE QUICK BROWN FOX JUMPS."
    start_dict = {"1": "the", "2": "quick", "3": "brown"}
    end_dict = {"1": "brown", "2": "fox", "3": "jumps."}
    result = locate_by_markers(text, start_dict, end_dict, case_sensitive=False, expected_phrase_length=3)

    assert result is not None, "Failed to locate phrase (case insensitive)"
    start, end = result
    assert text[start:end] == text


def test_smart_edit_locate_with_punctuation():
    """Test phrase location with punctuation."""
    text = '"Hello," said John politely. "How are you today?"'
    start_dict = {"1": '"Hello,"', "2": "said", "3": "John"}
    end_dict = {"1": "are", "2": "you", "3": 'today?"'}
    result = locate_by_markers(text, start_dict, end_dict, expected_phrase_length=3)

    assert result is not None, "Failed to locate phrase with punctuation"
    start, end = result
    assert text[start:end] == text


def test_smart_edit_locate_not_found():
    """Test phrase location returns None for missing markers and legacy strings."""
    text = "The quick brown fox."
    missing_start = {"1": "nonexistent", "2": "phrase", "3": "here"}
    missing_end = {"1": "also", "2": "missing", "3": "text"}

    assert locate_by_markers(text, missing_start, missing_end, expected_phrase_length=3) is None
    assert locate_by_markers(text, "nonexistent phrase", "also nonexistent") is None


def test_smart_edit_locate_with_counted_format():
    """Test phrase location with counted phrase format."""
    text = "The quick brown fox jumps over the lazy dog."
    start_dict = {"1": "The", "2": "quick", "3": "brown"}
    end_dict = {"1": "the", "2": "lazy", "3": "dog."}

    result = locate_by_markers(text, start_dict, end_dict, expected_phrase_length=3)

    assert result is not None, "Failed to locate with counted format"
    start, end = result
    assert text[start:end] == text


def test_smart_edit_locate_with_duplicate_words():
    """Test phrase location with duplicate words (the main reason for the new format)."""
    text = "the cat saw the dog and the cat ran away fast"
    start_dict = {"1": "the", "2": "cat", "3": "saw", "4": "the", "5": "dog"}
    end_dict = {"1": "the", "2": "cat", "3": "ran", "4": "away", "5": "fast"}

    result = locate_by_markers(text, start_dict, end_dict, expected_phrase_length=5)

    assert result is not None, "Failed to locate with duplicate words"
    start, end = result
    assert text[start:end] == text


def test_smart_edit_locate_in_markdown():
    """Test phrase location in markdown text."""
    start_dict = {"1": "#", "2": "The", "3": "Art"}
    end_dict = {"1": "prevent", "2": "than", "3": "to"}
    result = locate_by_markers(TEXT_MARKDOWN, start_dict, end_dict, expected_phrase_length=3)

    assert result is not None, "Failed to locate in markdown"
    start, end = result
    segment = TEXT_MARKDOWN[start:end]
    assert segment.startswith("# The Art")
    assert segment.endswith("prevent than to")


def test_smart_edit_locate_in_html():
    """Test phrase location in HTML text."""
    start_dict = {"1": "<h1>Welcome", "2": "to", "3": "Our"}
    end_dict = {"1": "or", "2": "call", "3": "555-1234.</p>"}
    result = locate_by_markers(TEXT_HTML, start_dict, end_dict, expected_phrase_length=3)

    assert result is not None, "Failed to locate in HTML"
    start, end = result
    segment = TEXT_HTML[start:end]
    assert segment.startswith("<h1>Welcome to Our")
    assert segment.endswith("or call 555-1234.</p>")


def test_smart_edit_realistic_workflow_with_optimal_length():
    """
    Test realistic workflow: find optimal phrase length FIRST, then locate.

    This is how the system actually works in production:
    1. Call find_optimal_phrase_length() to determine N
    2. Use N-word phrases for paragraph_start and paragraph_end
    3. Locate the segment
    """
    text = TEXT_MEDIUM

    optimal_n = find_optimal_phrase_length(text, min_n=4, max_n=20)
    assert optimal_n is not None, "Could not find optimal phrase length for TEXT_MEDIUM"

    words = text.split()
    start_idx = next((i - 1 for i, word in enumerate(words) if "autumn" in word.lower()), None)
    assert start_idx is not None, "Could not find start of target paragraph"

    start_words = words[start_idx:start_idx + optimal_n]
    start_dict = {str(i + 1): word for i, word in enumerate(start_words)}

    end_idx = next((i for i, word in enumerate(words) if "day." in word), None)
    assert end_idx is not None, "Could not find end of target paragraph"

    end_words = words[end_idx - optimal_n + 1:end_idx + 1]
    end_dict = {str(i + 1): word for i, word in enumerate(end_words)}

    result = locate_by_markers(text, start_dict, end_dict, expected_phrase_length=optimal_n)
    assert result is not None, (
        f"Failed to locate with {optimal_n}-word phrases: "
        f"start='{' '.join(start_words)}', end='{' '.join(end_words)}'"
    )

    segment = text[result[0]:result[1]]
    assert segment.startswith("One autumn evening,")
    assert segment.endswith("day.")


def test_smart_edit_locate_with_word_map_fallback():
    """
    Test fallback to word_map mode when phrases aren't unique within max_n.

    For highly repetitive text under a tight max_n, find_optimal_phrase_length
    returns None and the system falls back to word indices.
    """
    optimal_n = find_optimal_phrase_length(TEXT_REPETITIVE, min_n=4, max_n=12)
    assert optimal_n is None, "Expected repetitive text to require word_map fallback within max_n=12"

    word_map, _ = build_word_map(TEXT_REPETITIVE)
    assert word_map, "Failed to build word map"

    start_idx = None
    end_idx = None
    for i, token in enumerate(word_map):
        if token["word"] == "dog" and i > 0 and word_map[i - 1]["word"] == "The":
            start_idx = i - 1
            for j in range(i, min(i + 20, len(word_map))):
                if "park." in word_map[j]["word"]:
                    end_idx = j
                    break
            if end_idx is not None:
                break

    assert start_idx is not None and end_idx is not None, "Failed to locate sentence bounds in word map"

    result = locate_by_word_indices(TEXT_REPETITIVE, start_idx, end_idx, word_map)
    assert result is not None, "Failed to locate by word indices"

    segment = TEXT_REPETITIVE[result[0]:result[1]]
    assert segment == "The dog ran in the park."


# =============================================================================
# OPTIMAL PHRASE LENGTH TESTS
# =============================================================================

def test_smart_edit_optimal_length_short_text():
    """Test optimal phrase length for short text."""
    length = find_optimal_phrase_length(TEXT_SHORT, min_n=3, max_n=10)

    assert length is not None, "Should find optimal length for short text"
    assert 3 <= length <= 10, f"Length {length} outside expected range"


def test_smart_edit_optimal_length_medium_text():
    """Test optimal phrase length for medium text."""
    length = find_optimal_phrase_length(TEXT_MEDIUM, min_n=4, max_n=20)

    assert length is not None, "Should find optimal length for medium text"
    assert 4 <= length <= 20, f"Length {length} outside expected range"


def test_smart_edit_optimal_length_repetitive_text():
    """Test optimal phrase length for repetitive text requires a longer phrase."""
    length = find_optimal_phrase_length(TEXT_REPETITIVE, min_n=4, max_n=64)

    assert length is not None
    assert 12 < length <= 64, f"Expected repetitive text to need >12 words, got {length}"


def test_smart_edit_optimal_length_very_short():
    """Test optimal phrase length for very short text."""
    text = "Hello world."
    length = find_optimal_phrase_length(text, min_n=2, max_n=10)

    assert length is not None, "Should find length for short text"
    assert 2 <= length <= 10


# =============================================================================
# WORD MAP TESTS
# =============================================================================

def test_smart_edit_word_map_build():
    """Test word map building."""
    word_map, formatted = build_word_map(TEXT_SHORT)

    assert word_map, "Word map is empty"
    assert formatted, "Formatted string is empty"
    assert "WORD_MAP" in formatted, "Formatted string missing header"
    assert len(word_map) >= 10, f"Word map too short: {len(word_map)}"


def test_smart_edit_word_map_indices():
    """Test word map index accuracy."""
    text = "First second third fourth fifth."
    word_map, _ = build_word_map(text)

    assert len(word_map) == 5
    for token in word_map:
        extracted = text[token["start"]:token["end"]]
        assert extracted == token["word"], f"Index mismatch: '{extracted}' != '{token['word']}'"


def test_smart_edit_locate_by_word_indices():
    """Test location by word indices."""
    text = "The quick brown fox jumps over the lazy dog."
    word_map, _ = build_word_map(text)

    result = locate_by_word_indices(text, 2, 4, word_map)

    assert result is not None, "Failed to locate by indices"
    start, end = result
    assert text[start:end] == "brown fox jumps"


# =============================================================================
# NORMALIZATION TESTS
# =============================================================================

def test_smart_edit_normalize_curly_quotes():
    """Test normalization of curly quotes."""
    text = "\u201CHello\u201D and \u2018world\u2019"
    result = normalize_source_text(text)

    assert "\u201C" not in result and "\u201D" not in result
    assert "\u2018" not in result and "\u2019" not in result
    assert result == '"Hello" and \'world\''


def test_smart_edit_normalize_dashes():
    """Test normalization of em-dash and en-dash."""
    text = "Hello\u2014world and 2020\u20132025"
    result = normalize_source_text(text)

    assert "\u2014" not in result
    assert "\u2013" not in result
    assert result == "Hello--world and 2020-2025"


def test_smart_edit_normalize_ellipsis():
    """Test normalization of ellipsis."""
    text = "Wait\u2026 what?"
    result = normalize_source_text(text)

    assert "\u2026" not in result
    assert result == "Wait... what?"


def test_smart_edit_normalize_preserves_content():
    """Test that normalization preserves semantic content."""
    text = "Regular text without special characters."
    assert normalize_source_text(text) == text


def test_smart_edit_normalize_for_matching():
    """Test matching normalization."""
    text = 'He said "hello"'
    result = normalize_for_matching(text)

    assert '"' not in result
    assert result == "He said 'hello'"


def test_smart_edit_locate_after_normalization():
    """Test that location works after normalization."""
    text = "\u201CHello,\u201D she said \u2014 \u201Chow are you today?\u201D"
    normalized = normalize_source_text(text)

    start_dict = {"1": '"Hello,"', "2": "she", "3": "said"}
    end_dict = {"1": "are", "2": "you", "3": 'today?"'}
    result = locate_by_markers(normalized, start_dict, end_dict, expected_phrase_length=3)

    assert result is not None, "Failed to locate after normalization"
    start, end = result
    assert normalized[start:end] == normalized


# =============================================================================
# TEXT TYPE SPECIFIC TESTS
# =============================================================================

def test_smart_edit_with_markdown():
    """Test operations on markdown text."""
    editor = SmartTextEditor()

    delete_result = editor.delete(TEXT_MARKDOWN, "Complexity is the enemy of reliability")
    assert delete_result.success, f"Delete in markdown failed: {delete_result.errors}"
    assert "Complexity is the enemy of reliability" not in delete_result.content_after

    replace_result = editor.replace(TEXT_MARKDOWN, "best practices", "good habits")
    assert replace_result.success, f"Replace in markdown failed: {replace_result.errors}"
    assert "good habits" in replace_result.content_after
    assert "best practices" not in replace_result.content_after


def test_smart_edit_with_html():
    """Test operations on HTML text."""
    editor = SmartTextEditor()

    result = editor.delete(TEXT_HTML, "<strong>paragraph</strong>")
    assert result.success, f"Delete in HTML failed: {result.errors}"
    assert "<strong>paragraph</strong>" not in result.content_after
    assert "<p>This is a  with <em>various</em> HTML tags.</p>" in result.content_after


def test_smart_edit_with_special_chars():
    """Test operations on text with special characters."""
    editor = SmartTextEditor()
    normalized = normalize_source_text(TEXT_SPECIAL_CHARS)

    result = editor.replace(normalized, "victory was inevitable", "success was certain")
    assert result.success, f"Replace with special chars failed: {result.errors}"
    assert "success was certain" in result.content_after
    assert "victory was inevitable" not in result.content_after


def test_smart_edit_with_unicode():
    """Test operations on Unicode text."""
    editor = SmartTextEditor()

    result = editor.replace(TEXT_UNICODE, "hermoso jardin", "bonito parque")
    assert result.success, f"Replace in Unicode text failed: {result.errors}"
    assert "bonito parque" in result.content_after
    assert "hermoso jardin" not in result.content_after


def test_smart_edit_with_technical():
    """Test operations on technical/code text."""
    editor = SmartTextEditor()

    result = editor.replace(TEXT_TECHNICAL, "gpt-4o", "gpt-5")
    assert result.success, f"Replace in technical text failed: {result.errors}"
    assert '"model": "gpt-5"' in result.content_after
    assert "gpt-4o" not in result.content_after


def test_smart_edit_long_paragraph_locate():
    """Test phrase location in very long paragraph."""
    start_dict = {"1": "In", "2": "the", "3": "vast"}
    end_dict = {"1": "face", "2": "of", "3": "infinity."}
    result = locate_by_markers(TEXT_LONG_PARAGRAPH, start_dict, end_dict, expected_phrase_length=3)

    assert result is not None, "Failed to locate in long paragraph"
    start, end = result
    segment = TEXT_LONG_PARAGRAPH[start:end]
    assert segment.startswith("In the vast")
    assert segment.endswith("face of infinity.")


def _check_optimal_length_external_file():
    """Manual CLI check for optimal phrase length on files passed via --file."""
    if not EXTERNAL_TEST_FILES:
        pytest.skip("Manual CLI check: pass --file <path> to run")

    for filepath in EXTERNAL_TEST_FILES:
        text = Path(filepath).read_text(encoding="utf-8")
        length = find_optimal_phrase_length(text, min_n=4, max_n=64)
        assert length is None or 4 <= length <= 64, f"Unexpected optimal length {length} for {filepath}"


# =============================================================================
# EDGE CASE TESTS
# =============================================================================

def test_smart_edit_empty_text():
    """Test operations on empty text fail cleanly."""
    editor = SmartTextEditor()
    result = editor.delete("", "anything")

    assert not result.success
    assert result.content_after == ""
    assert result.errors


def test_smart_edit_single_word():
    """Test operations on single word."""
    editor = SmartTextEditor()
    result = editor.replace("Hello", "Hello", "Hi")

    assert result.success, f"Replace single word failed: {result.errors}"
    assert result.content_after == "Hi"


def test_smart_edit_whitespace_only():
    """Test operations on whitespace-only text fail cleanly."""
    editor = SmartTextEditor()
    text = "   \n\t  "
    result = editor.delete(text, "anything")

    assert not result.success
    assert result.content_after == text
    assert result.errors


def test_smart_edit_very_long_target():
    """Test with very long target phrase."""
    editor = SmartTextEditor()
    long_target = "word " * 100
    text = f"Start {long_target} End"

    result = editor.replace(text, long_target.strip(), "REPLACED")
    assert result.success, f"Replace long target failed: {result.errors}"
    assert result.content_after == "Start REPLACED  End"


def test_smart_edit_special_regex_chars():
    """Test with regex special characters in target."""
    editor = SmartTextEditor()
    text = "Price is $19.99 (20% off) [limited]"

    result = editor.replace(text, "$19.99", "$29.99")
    assert result.success, f"Replace with regex chars failed: {result.errors}"
    assert result.content_after == "Price is $29.99 (20% off) [limited]"


def test_smart_edit_newlines_in_target():
    """Test with newlines in target text."""
    editor = SmartTextEditor()
    text = "Line 1\nLine 2\nLine 3"

    result = editor.replace(text, "Line 1\nLine 2", "Lines combined")
    assert result.success, f"Replace with newlines failed: {result.errors}"
    assert result.content_after == "Lines combined\nLine 3"


def test_smart_edit_unicode_normalization():
    """Test Unicode normalization edge cases."""
    text = "Hello\u00A0world\u2003here"
    normalized = normalize_source_text(text)

    assert "\u00A0" not in normalized
    assert "Hello world" in normalized


def test_smart_edit_overlapping_markers():
    """Test phrase location with overlapping start/end markers."""
    text = "The quick brown fox jumps."
    start_dict = {"1": "quick", "2": "brown"}
    end_dict = {"1": "brown", "2": "fox"}
    result = locate_by_markers(text, start_dict, end_dict, expected_phrase_length=2)

    assert result is not None, "Should handle overlapping markers"
    start, end = result
    assert text[start:end] == "quick brown fox"


def test_smart_edit_markers_at_boundaries():
    """Test phrase location at text boundaries."""
    text = "Start word middle word end"
    start_dict = {"1": "Start", "2": "word"}
    end_dict = {"1": "word", "2": "end"}
    result = locate_by_markers(text, start_dict, end_dict, expected_phrase_length=2)

    assert result is not None, "Should find markers at boundaries"
    start, end = result
    assert start == 0
    assert text[start:end] == text


# =============================================================================
# AI-ASSISTED OPERATION TESTS (Require AI Service)
# =============================================================================

def _live_editor() -> SmartTextEditor:
    """Load the shared AI service only for explicitly selected live cases."""
    from ai_service import get_ai_service

    return SmartTextEditor(ai_service=get_ai_service())


@pytest.mark.integration
async def test_smart_edit_ai_rephrase():
    """Test AI-assisted rephrasing."""
    editor = _live_editor()
    text = "The cat sat on the mat. It was very comfortable there."

    result = await editor.rephrase(
        text,
        "The cat sat on the mat",
        model="gpt-4o-mini",
        temperature=0.5,
    )

    assert result.success, f"Rephrase failed: {result.errors}"
    assert result.content_after != text, "Text was not changed"


@pytest.mark.integration
async def test_smart_edit_ai_apply_edit():
    """Test AI-assisted custom edit."""
    editor = _live_editor()
    text = "The year was 1985 when the company was founded."

    result = await editor.apply_edit(
        content=text,
        target="The year was 1985",
        instruction="Change the year to 1987",
        model="gpt-4o-mini",
        temperature=0.3,
    )

    assert result.success, f"Apply edit failed: {result.errors}"
    assert "1987" in result.content_after, f"Edit not applied: {result.content_after}"


@pytest.mark.integration
async def test_smart_edit_ai_improve():
    """Test AI-assisted improvement."""
    editor = _live_editor()
    text = "He went to the store. He bought milk. He came back home."

    result = await editor.improve(
        text,
        "He went to the store. He bought milk. He came back home.",
        model="gpt-4o-mini",
    )

    assert result.success, f"Improve failed: {result.errors}"
    assert result.content_after.strip()


@pytest.mark.integration
async def test_smart_edit_ai_with_markdown():
    """Test AI edit on markdown text."""
    editor = _live_editor()

    result = await editor.apply_edit(
        content=TEXT_MARKDOWN,
        target="**Programming** is not just about writing code",
        instruction="Make this sentence more engaging and inspirational",
        model="gpt-4o-mini",
        preserve_length=True,
    )

    assert result.success, f"AI edit on markdown failed: {result.errors}"
    assert result.content_after != TEXT_MARKDOWN


@pytest.mark.integration
async def test_smart_edit_ai_with_long_text():
    """Test AI edit on longer text."""
    editor = _live_editor()

    result = await editor.apply_edit(
        content=TEXT_MEDIUM,
        target="Dreams are not always what they seem",
        instruction="Rephrase this wisdom in a more poetic way",
        model="gpt-4o-mini",
    )

    assert result.success, f"AI edit on long text failed: {result.errors}"
    assert result.content_after != TEXT_MEDIUM


@pytest.mark.integration
async def test_smart_edit_ai_random_instruction():
    """Test AI edit with random creative instruction."""
    import random
    instructions = [
        "Add more vivid imagery",
        "Make it sound more formal",
        "Add a touch of humor",
        "Make it more concise",
        "Add emotional depth",
        "Change the tone to be more optimistic",
    ]

    editor = _live_editor()
    instruction = random.choice(instructions)

    result = await editor.apply_edit(
        content=TEXT_MEDIUM,
        target="a wise old owl named Prometheus",
        instruction=instruction,
        model="gpt-4o-mini",
    )

    assert result.success, f"AI edit with instruction '{instruction}' failed: {result.errors}"
    assert result.content_after != TEXT_MEDIUM


# =============================================================================
# EXTERNAL FILE CHECKS (Manual CLI via --file, excluded from default pytest)
# =============================================================================

def _check_external_file_operations():
    """
    Manual CLI check for operations with external files passed via --file.

    Usage:
        python dev_tests/test_smart_edit_comprehensive.py --file "path/to/large_text.txt"
    """
    if not EXTERNAL_TEST_FILES:
        pytest.skip("Manual CLI check: pass --file <path> to run")

    for filepath in EXTERNAL_TEST_FILES:
        text = Path(filepath).read_text(encoding="utf-8")

        filename = os.path.basename(filepath)

        test_text = text[:50000] if len(text) > 50000 else text
        length = find_optimal_phrase_length(test_text, min_n=5, max_n=64)
        assert length is None or 5 <= length <= 64, f"Unexpected optimal length {length} for {filename}"

        map_text = text[:10000] if len(text) > 10000 else text
        word_map, _ = build_word_map(map_text)
        assert word_map, f"Failed to build word map for {filename}"

        editor = SmartTextEditor()
        words = text.split()[:100]
        if len(words) >= 10:
            sample = " ".join(words[:10])
            result = editor.delete(sample, words[0])
            assert result.success, f"Delete operation failed on {filename}: {result.errors}"
            assert result.content_after != sample


# =============================================================================
# INTEGRATION TESTS
# =============================================================================

def test_smart_edit_full_workflow_direct():
    """Test complete workflow with direct operations."""
    editor = SmartTextEditor()
    text = TEXT_MEDIUM

    result = editor.delete(text, "countless seasons")
    assert result.success, f"Step 1 (delete) failed: {result.errors}"
    text = result.content_after
    assert "countless seasons" not in text

    result = editor.replace(text, "wise old owl", "ancient wise owl")
    assert result.success, f"Step 2 (replace) failed: {result.errors}"
    text = result.content_after
    assert "ancient wise owl" in text
    assert "wise old owl" not in text

    result = editor.insert(text, " the Great", "Prometheus", where="after")
    assert result.success, f"Step 3 (insert) failed: {result.errors}"
    text = result.content_after
    assert "Prometheus the Great" in text

    result = editor.format(text, "golden key", "bold")
    assert result.success, f"Step 4 (format) failed: {result.errors}"
    assert "**golden key**" in result.content_after


@pytest.mark.integration
async def test_smart_edit_full_workflow_ai():
    """Test complete workflow with AI operations."""
    editor = _live_editor()
    text = TEXT_MEDIUM

    phrase_length = find_optimal_phrase_length(text, min_n=4, max_n=20)
    assert phrase_length is not None, "Could not find optimal phrase length"

    start_words = ["One", "autumn", "evening,", "a", "young", "rabbit", "named"]
    end_words = ["the", "dying", "light", "of", "day."]

    start_dict = {str(i + 1): w for i, w in enumerate(start_words[:max(phrase_length, 4)])}
    end_dict = {str(i + 1): w for i, w in enumerate(end_words[:max(phrase_length, 4)])}

    span = locate_by_markers(
        text, start_dict, end_dict, expected_phrase_length=min(phrase_length, len(start_dict))
    )
    assert span is not None, "Failed to locate segment"

    result = await editor.apply_edit(
        content=text,
        target=TextTarget(
            mode=TargetMode.POSITION,
            value=span,
            scope=TargetScope.PARAGRAPH,
        ),
        instruction="Make this passage more mysterious and atmospheric",
        model="gpt-4o-mini",
    )

    assert result.success, f"AI edit failed: {result.errors}"
    assert result.content_after != text


# =============================================================================
# TEST RUNNER
# =============================================================================

def run_direct_tests():
    """Run all direct operation tests."""
    print("\n" + "=" * 70)
    print("DIRECT OPERATIONS (No AI)")
    print("=" * 70)

    tests = [
        ("test_smart_edit_direct_delete_simple", test_smart_edit_direct_delete_simple),
        ("test_smart_edit_direct_delete_multiple_occurrences", test_smart_edit_direct_delete_multiple_occurrences),
        ("test_smart_edit_direct_delete_not_found", test_smart_edit_direct_delete_not_found),
        ("test_smart_edit_direct_replace_simple", test_smart_edit_direct_replace_simple),
        ("test_smart_edit_direct_replace_longer", test_smart_edit_direct_replace_longer),
        ("test_smart_edit_direct_replace_shorter", test_smart_edit_direct_replace_shorter),
        ("test_smart_edit_direct_insert_after", test_smart_edit_direct_insert_after),
        ("test_smart_edit_direct_insert_before", test_smart_edit_direct_insert_before),
        ("test_smart_edit_direct_format_bold", test_smart_edit_direct_format_bold),
        ("test_smart_edit_direct_format_italic", test_smart_edit_direct_format_italic),
        ("test_smart_edit_direct_operations_preserve_other_text", test_smart_edit_direct_operations_preserve_other_text),
    ]

    for name, test_func in tests:
        result = run_test(name, test_func)
        runner.add_result(result)


def run_localization_tests():
    """Run all phrase localization tests."""
    print("\n" + "=" * 70)
    print("PHRASE LOCALIZATION")
    print("=" * 70)

    tests = [
        ("test_smart_edit_locate_simple_phrase", test_smart_edit_locate_simple_phrase),
        ("test_smart_edit_locate_partial_phrase", test_smart_edit_locate_partial_phrase),
        ("test_smart_edit_locate_case_insensitive", test_smart_edit_locate_case_insensitive),
        ("test_smart_edit_locate_with_punctuation", test_smart_edit_locate_with_punctuation),
        ("test_smart_edit_locate_not_found", test_smart_edit_locate_not_found),
        ("test_smart_edit_locate_with_counted_format", test_smart_edit_locate_with_counted_format),
        ("test_smart_edit_locate_with_duplicate_words", test_smart_edit_locate_with_duplicate_words),
        ("test_smart_edit_locate_in_markdown", test_smart_edit_locate_in_markdown),
        ("test_smart_edit_locate_in_html", test_smart_edit_locate_in_html),
        ("test_smart_edit_realistic_workflow_with_optimal_length", test_smart_edit_realistic_workflow_with_optimal_length),
        ("test_smart_edit_locate_with_word_map_fallback", test_smart_edit_locate_with_word_map_fallback),
        ("test_smart_edit_optimal_length_short_text", test_smart_edit_optimal_length_short_text),
        ("test_smart_edit_optimal_length_medium_text", test_smart_edit_optimal_length_medium_text),
        ("test_smart_edit_optimal_length_repetitive_text", test_smart_edit_optimal_length_repetitive_text),
        ("test_smart_edit_optimal_length_very_short", test_smart_edit_optimal_length_very_short),
        ("test_smart_edit_word_map_build", test_smart_edit_word_map_build),
        ("test_smart_edit_word_map_indices", test_smart_edit_word_map_indices),
        ("test_smart_edit_locate_by_word_indices", test_smart_edit_locate_by_word_indices),
    ]

    for name, test_func in tests:
        result = run_test(name, test_func)
        runner.add_result(result)


def run_normalization_tests():
    """Run all normalization tests."""
    print("\n" + "=" * 70)
    print("TEXT NORMALIZATION")
    print("=" * 70)

    tests = [
        ("test_smart_edit_normalize_curly_quotes", test_smart_edit_normalize_curly_quotes),
        ("test_smart_edit_normalize_dashes", test_smart_edit_normalize_dashes),
        ("test_smart_edit_normalize_ellipsis", test_smart_edit_normalize_ellipsis),
        ("test_smart_edit_normalize_preserves_content", test_smart_edit_normalize_preserves_content),
        ("test_smart_edit_normalize_for_matching", test_smart_edit_normalize_for_matching),
        ("test_smart_edit_locate_after_normalization", test_smart_edit_locate_after_normalization),
    ]

    for name, test_func in tests:
        result = run_test(name, test_func)
        runner.add_result(result)


def run_counted_phrase_tests():
    """Run counted phrase format tests from dev_tests/test_counted_phrase.py."""
    from dev_tests import test_counted_phrase as counted_suite

    print("\n" + "=" * 70)
    print("COUNTED PHRASE FORMAT (delegated to test_counted_phrase.py)")
    print("=" * 70)

    tests = [
        ("test_parse_counted_phrase_valid", counted_suite.test_parse_counted_phrase_valid),
        ("test_parse_counted_phrase_invalid", counted_suite.test_parse_counted_phrase_invalid),
        ("test_validate_counted_phrase_format", counted_suite.test_validate_counted_phrase_format),
        ("test_extract_phrase_from_response", counted_suite.test_extract_phrase_from_response),
    ]

    for name, test_func in tests:
        result = run_test(name, test_func)
        runner.add_result(result)


def run_text_type_tests():
    """Run tests for different text types."""
    print("\n" + "=" * 70)
    print("TEXT TYPE SPECIFIC")
    print("=" * 70)

    tests = [
        ("test_smart_edit_with_markdown", test_smart_edit_with_markdown),
        ("test_smart_edit_with_html", test_smart_edit_with_html),
        ("test_smart_edit_with_special_chars", test_smart_edit_with_special_chars),
        ("test_smart_edit_with_unicode", test_smart_edit_with_unicode),
        ("test_smart_edit_with_technical", test_smart_edit_with_technical),
        ("test_smart_edit_long_paragraph_locate", test_smart_edit_long_paragraph_locate),
        ("_check_optimal_length_external_file", _check_optimal_length_external_file),
    ]

    for name, test_func in tests:
        result = run_test(name, test_func)
        runner.add_result(result)


def run_edge_case_tests():
    """Run all edge case tests."""
    print("\n" + "=" * 70)
    print("EDGE CASES")
    print("=" * 70)

    tests = [
        ("test_smart_edit_empty_text", test_smart_edit_empty_text),
        ("test_smart_edit_single_word", test_smart_edit_single_word),
        ("test_smart_edit_whitespace_only", test_smart_edit_whitespace_only),
        ("test_smart_edit_very_long_target", test_smart_edit_very_long_target),
        ("test_smart_edit_special_regex_chars", test_smart_edit_special_regex_chars),
        ("test_smart_edit_newlines_in_target", test_smart_edit_newlines_in_target),
        ("test_smart_edit_unicode_normalization", test_smart_edit_unicode_normalization),
        ("test_smart_edit_overlapping_markers", test_smart_edit_overlapping_markers),
        ("test_smart_edit_markers_at_boundaries", test_smart_edit_markers_at_boundaries),
    ]

    for name, test_func in tests:
        result = run_test(name, test_func)
        runner.add_result(result)


def run_external_file_tests():
    """Run tests with external files."""
    print("\n" + "=" * 70)
    print("EXTERNAL FILES")
    print("=" * 70)

    tests = [
        ("_check_external_file_operations", _check_external_file_operations),
    ]

    for name, test_func in tests:
        result = run_test(name, test_func)
        runner.add_result(result)


def run_integration_tests():
    """Run integration tests (direct only)."""
    print("\n" + "=" * 70)
    print("INTEGRATION (Direct)")
    print("=" * 70)

    tests = [
        ("test_smart_edit_full_workflow_direct", test_smart_edit_full_workflow_direct),
    ]

    for name, test_func in tests:
        result = run_test(name, test_func)
        runner.add_result(result)


async def run_ai_tests():
    """Run all AI-assisted tests."""
    print("\n" + "=" * 70)
    print("AI-ASSISTED OPERATIONS")
    print("=" * 70)

    tests = [
        ("test_smart_edit_ai_rephrase", test_smart_edit_ai_rephrase),
        ("test_smart_edit_ai_apply_edit", test_smart_edit_ai_apply_edit),
        ("test_smart_edit_ai_improve", test_smart_edit_ai_improve),
        ("test_smart_edit_ai_with_markdown", test_smart_edit_ai_with_markdown),
        ("test_smart_edit_ai_with_long_text", test_smart_edit_ai_with_long_text),
        ("test_smart_edit_ai_random_instruction", test_smart_edit_ai_random_instruction),
        ("test_smart_edit_full_workflow_ai", test_smart_edit_full_workflow_ai),
    ]

    for name, test_func in tests:
        result = await run_async_test(name, test_func)
        runner.add_result(result)


def main():
    global EXTERNAL_TEST_FILES

    parser = argparse.ArgumentParser(description="Comprehensive Smart Edit Test Suite")
    parser.add_argument("--file", type=str, action="append", dest="files",
                       help="Path to external text file to test (can be specified multiple times)")
    parser.add_argument("--category", type=str,
                       choices=["direct", "localization", "normalization", "counted",
                               "text_types", "edge", "external", "ai", "integration", "all"],
                       default="all", help="Test category to run")
    parser.add_argument("--skip-ai", action="store_true", help="Skip AI-assisted tests")
    args = parser.parse_args()

    # Populate external test files
    if args.files:
        EXTERNAL_TEST_FILES = args.files

    print("=" * 70)
    print("SMART EDIT COMPREHENSIVE TEST SUITE")
    print("=" * 70)
    print(f"Category: {args.category}")
    if EXTERNAL_TEST_FILES:
        print(f"External files: {len(EXTERNAL_TEST_FILES)} file(s)")
        for f in EXTERNAL_TEST_FILES:
            print(f"  - {os.path.basename(f)}")
    print()

    # Run selected test categories
    if args.category in ["direct", "all"]:
        run_direct_tests()

    if args.category in ["localization", "all"]:
        run_localization_tests()

    if args.category in ["normalization", "all"]:
        run_normalization_tests()

    if args.category in ["counted", "all"]:
        run_counted_phrase_tests()

    if args.category in ["text_types", "all"]:
        run_text_type_tests()

    if args.category in ["edge", "all"]:
        run_edge_case_tests()

    if args.category in ["external", "all"]:
        run_external_file_tests()

    if args.category in ["integration", "all"]:
        run_integration_tests()

    # AI tests require async
    if args.category in ["ai", "all"] and not args.skip_ai:
        asyncio.run(run_ai_tests())

    # Print summary
    success = runner.print_summary()

    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
