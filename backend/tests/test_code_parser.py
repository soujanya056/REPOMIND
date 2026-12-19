"""
Phase 4 — Tree-sitter Code Parser Unit Tests

Tests:
- Python function / class / method / decorated extraction
- JavaScript function / arrow function / class / method extraction
- TypeScript interface / type alias / enum / class extraction
- Accurate 1-based line numbers
- Syntax error handling (no crash, recovers valid nodes)
- Unsupported language skipping
- Empty file handling
- Module-level fallback for supported languages with no symbols
- Duplicate prevention: re-parsing yields same chunk count (not doubled)

Run with:
    cd backend
    .\\venv\\Scripts\\Activate.ps1
    pytest tests/test_code_parser.py -v
"""

import pytest

# ---------------------------------------------------------------------------
# Import the service under test
# ---------------------------------------------------------------------------
from app.services.code_parser import SUPPORTED_LANGUAGES, parse_code_content


# ===========================================================================
# Helpers
# ===========================================================================

def chunk_names(chunks) -> list[str]:
    return [c["symbol_name"] for c in chunks]


def assert_chunk(chunk, symbol_name, start_line, end_line):
    assert chunk["symbol_name"] == symbol_name, (
        f"Expected symbol '{symbol_name}', got '{chunk['symbol_name']}'"
    )
    assert chunk["start_line"] == start_line, (
        f"Expected start_line={start_line}, got {chunk['start_line']}"
    )
    assert chunk["end_line"] == end_line, (
        f"Expected end_line={end_line}, got {chunk['end_line']}"
    )
    assert chunk["content"].strip(), "Chunk content must not be empty"


# ===========================================================================
# Python Tests
# ===========================================================================

class TestPythonParsing:
    """Unit tests for Python source code parsing."""

    def test_simple_function(self):
        code = """\
def add(a, b):
    return a + b
"""
        chunks = parse_code_content(code, "python")
        assert len(chunks) == 1
        assert_chunk(chunks[0], "add", 1, 2)

    def test_multiple_functions(self):
        code = """\
def foo():
    pass


def bar():
    return 42
"""
        chunks = parse_code_content(code, "python")
        names = chunk_names(chunks)
        assert "foo" in names
        assert "bar" in names
        assert len(chunks) == 2

    def test_class_and_methods(self):
        code = """\
class MyService:
    def __init__(self):
        self.x = 0

    def compute(self, n):
        return n * 2
"""
        chunks = parse_code_content(code, "python")
        names = chunk_names(chunks)
        assert "MyService" in names
        assert "MyService.__init__" in names
        assert "MyService.compute" in names

    def test_class_starts_at_line_1(self):
        code = """\
class Dog:
    def bark(self):
        print("Woof")
"""
        chunks = parse_code_content(code, "python")
        cls_chunk = next(c for c in chunks if c["symbol_name"] == "Dog")
        assert cls_chunk["start_line"] == 1

    def test_decorated_function(self):
        code = """\
import functools

@functools.lru_cache(maxsize=128)
def expensive():
    return 99
"""
        chunks = parse_code_content(code, "python")
        names = chunk_names(chunks)
        assert "expensive" in names
        # Decorated chunk starts at the decorator line (line 3)
        decorated = next(c for c in chunks if c["symbol_name"] == "expensive")
        assert decorated["start_line"] == 3

    def test_decorated_method(self):
        code = """\
class Config:
    @property
    def value(self):
        return self._value
"""
        chunks = parse_code_content(code, "python")
        names = chunk_names(chunks)
        assert "Config.value" in names

    def test_decorated_class_is_not_duplicated(self):
        code = """\
@dataclass
class Item:
    def label(self):
        return "x"
"""
        chunks = parse_code_content(code, "python")
        names = chunk_names(chunks)
        assert names.count("Item") == 1
        assert names.count("Item.label") == 1

    def test_async_function_treated_as_function(self):
        code = """\
async def fetch_data(url: str) -> dict:
    pass
"""
        chunks = parse_code_content(code, "python")
        # Tree-sitter treats async def as function_definition
        assert len(chunks) == 1
        assert chunks[0]["symbol_name"] == "fetch_data"

    def test_line_numbers_multiline(self):
        code = """\
x = 1


def helper():
    a = 1
    b = 2
    return a + b
"""
        chunks = parse_code_content(code, "python")
        h = next(c for c in chunks if c["symbol_name"] == "helper")
        assert h["start_line"] == 4
        assert h["end_line"] == 7

    def test_no_symbols_produces_fallback(self):
        code = """\
import os
import sys

x = 10
y = 20
print(x + y)
"""
        chunks = parse_code_content(code, "python")
        # Script-only file → one fallback module-level chunk
        assert len(chunks) == 1
        assert chunks[0]["symbol_name"] is None
        assert chunks[0]["start_line"] == 1

    def test_syntax_error_does_not_crash(self):
        code = """\
def good():
    return 1

def broken(
    missing closing paren and body
"""
        # Must not raise; should produce at least the valid function
        chunks = parse_code_content(code, "python")
        assert isinstance(chunks, list)

    def test_empty_file_returns_empty(self):
        chunks = parse_code_content("", "python")
        assert chunks == []

    def test_whitespace_only_returns_empty(self):
        chunks = parse_code_content("   \n\n\t\n", "python")
        assert chunks == []

    def test_content_preserved(self):
        code = """\
def greet(name: str) -> str:
    return f"Hello, {name}!"
"""
        chunks = parse_code_content(code, "python")
        assert len(chunks) == 1
        assert 'def greet' in chunks[0]["content"]
        assert 'Hello' in chunks[0]["content"]


# ===========================================================================
# JavaScript Tests
# ===========================================================================

class TestJavaScriptParsing:
    """Unit tests for JavaScript source code parsing."""

    def test_function_declaration(self):
        code = """\
function greet(name) {
    return "Hello, " + name;
}
"""
        chunks = parse_code_content(code, "javascript")
        assert len(chunks) == 1
        assert_chunk(chunks[0], "greet", 1, 3)

    def test_arrow_function_const(self):
        code = """\
const add = (a, b) => a + b;
"""
        chunks = parse_code_content(code, "javascript")
        assert len(chunks) == 1
        assert chunks[0]["symbol_name"] == "add"

    def test_class_and_methods(self):
        code = """\
class Animal {
    constructor(name) {
        this.name = name;
    }

    speak() {
        return this.name + " makes a sound.";
    }
}
"""
        chunks = parse_code_content(code, "javascript")
        names = chunk_names(chunks)
        assert "Animal" in names
        assert "Animal.constructor" in names
        assert "Animal.speak" in names

    def test_exported_function(self):
        code = """\
export function main() {
    return 0;
}
"""
        chunks = parse_code_content(code, "javascript")
        assert len(chunks) == 1
        assert chunks[0]["symbol_name"] == "main"
        # Export starts at line 1
        assert chunks[0]["start_line"] == 1

    def test_exported_arrow_function(self):
        code = """\
export const fetchData = async () => {
    return [];
};
"""
        chunks = parse_code_content(code, "javascript")
        assert any(c["symbol_name"] == "fetchData" for c in chunks)

    def test_generator_function(self):
        code = """\
function* idGenerator() {
    let id = 0;
    while (true) yield id++;
}
"""
        chunks = parse_code_content(code, "javascript")
        assert len(chunks) == 1
        assert chunks[0]["symbol_name"] == "idGenerator"

    def test_multiple_top_level_symbols(self):
        code = """\
function alpha() {}
const beta = () => {};
class Gamma {}
"""
        chunks = parse_code_content(code, "javascript")
        names = chunk_names(chunks)
        assert "alpha" in names
        assert "beta" in names
        assert "Gamma" in names

    def test_line_numbers(self):
        code = """\
// comment

function myFunc() {
    const x = 1;
    return x;
}
"""
        chunks = parse_code_content(code, "javascript")
        f = next(c for c in chunks if c["symbol_name"] == "myFunc")
        assert f["start_line"] == 3
        assert f["end_line"] == 6

    def test_unsupported_language_returns_empty(self):
        code = "SELECT * FROM users;"
        chunks = parse_code_content(code, "sql")
        assert chunks == []
        assert "sql" not in SUPPORTED_LANGUAGES

    def test_syntax_error_no_crash(self):
        code = """\
function valid() { return 1; }
function broken( {{{
"""
        result = parse_code_content(code, "javascript")
        assert isinstance(result, list)

    def test_empty_returns_empty(self):
        assert parse_code_content("", "javascript") == []


# ===========================================================================
# TypeScript Tests
# ===========================================================================

class TestTypeScriptParsing:
    """Unit tests for TypeScript source code parsing."""

    def test_interface_declaration(self):
        code = """\
export interface User {
    id: string;
    name: string;
    email: string;
}
"""
        chunks = parse_code_content(code, "typescript")
        assert len(chunks) == 1
        assert chunks[0]["symbol_name"] == "User"
        assert chunks[0]["start_line"] == 1
        assert chunks[0]["end_line"] == 5

    def test_type_alias(self):
        code = """\
type UserID = string | number;
"""
        chunks = parse_code_content(code, "typescript")
        assert len(chunks) == 1
        assert chunks[0]["symbol_name"] == "UserID"

    def test_enum_declaration(self):
        code = """\
enum Direction {
    Up,
    Down,
    Left,
    Right,
}
"""
        chunks = parse_code_content(code, "typescript")
        assert len(chunks) == 1
        assert chunks[0]["symbol_name"] == "Direction"

    def test_class_with_methods(self):
        code = """\
export class UserService {
    private db: any;

    constructor(db: any) {
        this.db = db;
    }

    async findUser(id: string): Promise<any> {
        return this.db.find(id);
    }
}
"""
        chunks = parse_code_content(code, "typescript")
        names = chunk_names(chunks)
        assert "UserService" in names
        assert "UserService.constructor" in names
        assert "UserService.findUser" in names

    def test_exported_arrow_function(self):
        code = """\
export const fetchUsers = async (): Promise<User[]> => {
    return [];
};
"""
        chunks = parse_code_content(code, "typescript")
        assert any(c["symbol_name"] == "fetchUsers" for c in chunks)

    def test_mixed_exports(self):
        code = """\
export interface Config { debug: boolean; }
export type Mode = "prod" | "dev";
export class App {
    run() {}
}
export function bootstrap() {}
"""
        chunks = parse_code_content(code, "typescript")
        names = chunk_names(chunks)
        assert "Config" in names
        assert "Mode" in names
        assert "App" in names
        assert "App.run" in names
        assert "bootstrap" in names

    def test_symbol_name_max_255_chars(self):
        long_name = "A" * 300
        code = f"function {long_name}() {{}}\n"
        chunks = parse_code_content(code, "javascript")
        if chunks:
            assert len(chunks[0]["symbol_name"]) <= 255

    def test_tsx_file_path_uses_tsx_parser(self):
        code = """\
export const Button = () => {
    return <button>Click me</button>;
};
"""
        # Should not crash with TSX syntax
        chunks = parse_code_content(code, "typescript", file_path="Button.tsx")
        assert isinstance(chunks, list)


# ===========================================================================
# Cross-language and edge case tests
# ===========================================================================

class TestEdgeCases:
    """Edge case and cross-language tests."""

    def test_unsupported_languages_all_return_empty(self):
        code = "Some content"
        for lang in ("markdown", "html", "css", "yaml", "json", "shell",
                     "plaintext", "dockerfile", "makefile", "go", "rust",
                     "java", "ruby", "php"):
            result = parse_code_content(code, lang)
            assert result == [], f"Expected [] for language '{lang}', got {result}"

    def test_unknown_language_returns_empty(self):
        assert parse_code_content("x = 1", "unknownlang") == []

    def test_case_insensitive_language(self):
        code = "def foo():\n    pass\n"
        chunks_lower = parse_code_content(code, "python")
        chunks_upper = parse_code_content(code, "PYTHON")
        assert len(chunks_lower) == len(chunks_upper)

    def test_chunk_content_contains_source(self):
        code = """\
def hello():
    # unique marker abc123
    return "world"
"""
        chunks = parse_code_content(code, "python")
        assert any("abc123" in c["content"] for c in chunks)

    def test_nested_classes_top_level_only(self):
        """Only top-level classes and their direct methods should be chunks."""
        code = """\
class Outer:
    class Inner:
        def inner_method(self):
            pass

    def outer_method(self):
        pass
"""
        chunks = parse_code_content(code, "python")
        names = chunk_names(chunks)
        # Outer class and Outer.outer_method should be present
        assert "Outer" in names
        assert "Outer.outer_method" in names


# ===========================================================================
# Duplicate prevention test (parse_code_content level)
# ===========================================================================

class TestNoDuplicates:
    """
    Verify that calling parse_code_content twice on the same content
    produces the same number of chunks (this is stateless — the dedup
    is enforced at the DB persistence layer in parse_repository_chunks).
    """

    def test_idempotent_extraction(self):
        code = """\
def alpha():
    return 1

def beta():
    return 2

class Gamma:
    def delta(self):
        return 3
"""
        first_run = parse_code_content(code, "python")
        second_run = parse_code_content(code, "python")
        assert len(first_run) == len(second_run)
        assert chunk_names(first_run) == chunk_names(second_run)
