"""Decode every generated word of every shipped table with a local assembler build, then assemble the text again."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("cx_assembler_tables", Path(__file__).with_name("test_assembler_tables.py"))
tables = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tables)


def test_every_generated_word_round_trips():
    tables.check_tables(every_word=True)
