"""
Pytest configuration -- ensures the project root is on sys.path so
`from agent.sql_tool import ...` etc. resolve correctly regardless of
which directory pytest is invoked from.
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
