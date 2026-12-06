"""Root conftest.

Its mere presence puts the project root on sys.path (pytest prepend import
mode), so tests can `import engine.*` without installing the package.
"""
