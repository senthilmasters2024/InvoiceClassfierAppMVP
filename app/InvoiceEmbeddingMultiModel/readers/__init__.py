"""
Document readers package
"""
from readers.reader_factory import ReaderFactory
from readers.txt_reader import TxtReader
from readers.md_reader import MdReader
from readers.json_reader import JsonReader
from readers.pdf_reader import PdfReader

__all__ = [
    'ReaderFactory',
    'TxtReader',
    'MdReader',
    'JsonReader',
    'PdfReader'
]
